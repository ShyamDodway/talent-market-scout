"""Graph nodes. Each takes the typed state and returns a partial update."""
from __future__ import annotations

import logging
import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import analysis as an
from .config import get_llm, settings
from .llm_utils import structured
from .schemas import (BatchExtraction, ClarityCheck, HiringOutlook, HiringRequest, Insight, LLMBrief,
                      MarketBrief, Recommendations, RunNotes, SalaryBand, SearchPlan)
from .tools import search_jobs

log = logging.getLogger("scout")


class ScoutState(TypedDict, total=False):
    """Typed graph state.
    user_input      raw form values from the UI/CLI (role, location, seniority, work_mode, currency, notes)
    request         cleaned HiringRequest (dict) - updated after clarification
    clarify_rounds  how many times we paused (capped, so a vague user cannot loop us forever)
    questions       pending 1-3 clarifying questions
    qa              [{question, answer}] history of the pause(s)  (append-only)
    assumptions     things we assumed instead of knowing         (append-only)
    plan            SearchPlan (dict)
    postings        deduplicated, relevance-filtered postings (dicts)
    broaden_count   retries used (max 2)
    sources/warnings  provenance + failures for the run notes   (append-only)
    batch_results   per-batch LLM extraction, merged after parallel Send fan-out (append-only)
    facts           computed statistics + candidate insights
    brief / brief_md final structured brief (dict) and its Markdown rendering
    """
    user_input: dict
    request: dict
    clarify_rounds: int
    questions: list[str]
    qa: Annotated[list[dict], operator.add]
    assumptions: Annotated[list[str], operator.add]
    plan: dict
    postings: list[dict]
    broaden_count: int
    sources: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    batch_results: Annotated[list[dict], operator.add]
    facts: dict
    brief: dict
    brief_md: str


AMBIGUOUS_ROLES = {"engineer", "developer", "manager", "analyst", "consultant", "designer", "scientist",
                   "specialist", "executive", "associate", "officer", "administrator", "technician"}
VAGUE = re.compile(r"^\s*(idk|i don'?t know|not sure|any|anything|whatever|dunno|n/?a|none|\?+|-+)?\s*$", re.I)
COUNTRY_HINTS = {"india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "hyderabad": "in",
                 "pune": "in", "chennai": "in", "texas": "us", "usa": "us", "united states": "us", "new york": "us",
                 "california": "us", "seattle": "us", "austin": "us", "uk": "gb", "london": "gb", "canada": "ca",
                 "toronto": "ca", "australia": "au", "sydney": "au", "germany": "de", "berlin": "de",
                 "singapore": "sg", "france": "fr", "paris": "fr", "netherlands": "nl", "amsterdam": "nl"}


def _guess_country(location: str) -> str:
    loc = location.lower()
    return next((c for k, c in COUNTRY_HINTS.items() if k in loc), "")


# ---------------------------------------------------------------- 1. intake
def intake(state: ScoutState, config: RunnableConfig, store: BaseStore) -> dict:
    u = state.get("user_input", {})
    req = HiringRequest(role=(u.get("role") or "").strip(), location=(u.get("location") or "").strip(),
                        seniority=(u.get("seniority") or "").strip(), work_mode=(u.get("work_mode") or "").strip(),
                        currency=(u.get("currency") or "").strip(), notes=(u.get("notes") or "").strip())
    uid = config.get("configurable", {}).get("user_id", "default")
    upd: dict[str, Any] = {"clarify_rounds": 0, "broaden_count": 0, "postings": []}
    prefs = store.get(("prefs", uid), "profile")
    if not req.currency and prefs and prefs.value.get("currency"):  # long-term memory
        req.currency = prefs.value["currency"]
        upd["assumptions"] = [f"Currency '{req.currency}' recalled from your saved preferences."]
    req.country = _guess_country(req.location)
    upd["request"] = req.model_dump()
    return upd


# ---------------------------------------------------------------- 2. clarity decision
CLARITY_SYS = """You triage hiring requests for a labour-market analyst. Default to is_clear=true.
Mark is_clear=false ONLY if: (a) the role is a single generic word that spans different professions
("Engineer", "Manager", "Analyst" alone - could be civil, software, mechanical...), or (b) the location is
missing. A named city, state or country is ALWAYS a clear location: never ask city-vs-state or remote-vs-onsite.
"Data Analyst" in "Bangalore" is clear. "Engineer" in "Texas" is NOT clear (which kind of engineer?).
If the user already answered earlier questions, merge the answers into `request` (e.g. role "Software Engineer")
and set is_clear=true. If not clear, ask 1-3 SHORT questions. Fill `request`; country = lowercase ISO-2 if known."""


def _heuristic_clarity(req: dict) -> tuple[bool, list[str]]:
    qs = []
    role = req.get("role", "").lower().split()
    if not role:
        qs.append("Which role are you hiring for (job title)?")
    elif len(role) == 1 and role[0] in AMBIGUOUS_ROLES:
        qs.append(f"'{req['role']}' is broad - which kind (e.g. software, data, civil, mechanical)?")
    if not req.get("location"):
        qs.append("Which city, state or country should we look at?")
    return (not qs), qs


def clarity_check(state: ScoutState) -> dict:
    req = state["request"]
    rounds = state.get("clarify_rounds", 0)
    qa = state.get("qa", [])
    ok_h, qs_h = _heuristic_clarity(req)
    try:
        qa_txt = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "(none)"
        res = structured(ClarityCheck, CLARITY_SYS,
                         f"Request: {req}\nPrevious clarifications:\n{qa_txt}\nClarification rounds so far: {rounds}")
        merged = res.request.model_dump()
        merged["country"] = merged.get("country") or req.get("country") or _guess_country(merged.get("location", ""))
        for k in ("seniority", "work_mode", "currency"):
            merged[k] = merged.get(k) or req.get(k, "")
        is_clear, questions = res.is_clear, res.questions[:3]
        if not merged.get("role") or not merged.get("location"):  # model may not drop required fields
            is_clear, questions = False, questions or qs_h
    except Exception as e:  # noqa: BLE001 - LLM unusable -> fall back to rules
        merged, is_clear, questions = dict(req), ok_h, qs_h
        if qa:  # rule-based merge of the user's answers: fold them into the request
            ans = " ".join(x["answer"] for x in qa if not VAGUE.match(x["answer"]))
            if len(req["role"].split()) == 1 and ans:
                first = ans.split(".")[0]
                merged["role"] = first if req["role"].lower() in first.lower() else f"{first} {req['role']}"
            merged["notes"] = (req.get("notes", "") + " " + ans).strip()
            is_clear, questions = True, []
        return_warn = [f"Clarity check used rule-based fallback ({str(e)[:80]})"]
    else:
        return_warn = []
        if not is_clear and not questions:
            questions = qs_h or ["Could you add detail on the exact role and location?"]
    upd: dict[str, Any] = {"request": merged, "warnings": return_warn}
    if not is_clear and rounds >= settings().max_clarify_rounds:
        upd["assumptions"] = [f"Request stayed vague after {rounds} clarification round(s); proceeding with "
                              f"role='{merged.get('role')}', location='{merged.get('location')}' as given."]
        is_clear = True
    upd["questions"] = [] if is_clear else questions
    return upd


def route_after_clarity(state: ScoutState) -> str:
    return "ask_user" if state.get("questions") else "plan_search"


# ---------------------------------------------------------------- 2b. HUMAN-IN-THE-LOOP pause
def ask_user(state: ScoutState) -> dict:
    questions = state["questions"]
    # Execution stops here; the graph state is checkpointed. Command(resume=...) returns here.
    answer = interrupt({"type": "clarify", "questions": questions, "round": state.get("clarify_rounds", 0) + 1})
    if isinstance(answer, dict):
        answers = [str(answer.get(q, "")) for q in questions]
    elif isinstance(answer, (list, tuple)):
        answers = [str(a) for a in answer]
    else:
        answers = [str(answer)]
    answers += [""] * (len(questions) - len(answers))
    qa, assumptions = [], []
    for q, a in zip(questions, answers):
        if VAGUE.match(a):
            assumptions.append(f"No usable answer to '{q}' - proceeding with a broad interpretation.")
            a = a.strip() or "(no answer)"
        qa.append({"question": q, "answer": a})
    return {"qa": qa, "assumptions": assumptions, "questions": [], "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# ---------------------------------------------------------------- 3. plan
PLAN_SYS = """You plan a job-postings search. Give 2-4 realistic title variants (synonyms a job board would use),
the location, lowercase ISO-2 country, max_age_days (30 default) and must_match_terms: 1-4 lowercase words,
at least one of which must appear in a relevant posting's title (e.g. ['data','analyst'])."""


def plan_search(state: ScoutState) -> dict:
    req, s = state["request"], settings()
    qa = "; ".join(f"{x['question']} -> {x['answer']}" for x in state.get("qa", []))
    try:
        plan = structured(SearchPlan, PLAN_SYS, f"Hiring request: {req}\nClarifications: {qa or 'none'}")
        plan.target_postings = s.target_postings
        plan.country = plan.country or req.get("country", "")
    except Exception as e:  # noqa: BLE001
        base = f"{req['seniority']} {req['role']}".strip()
        plan = SearchPlan(title_variants=list(dict.fromkeys([base, req["role"]])), location=req["location"],
                          country=req.get("country", ""), target_postings=s.target_postings,
                          must_match_terms=[w for w in re.findall(r"[a-z]+", req["role"].lower()) if len(w) > 2])
        return {"plan": plan.model_dump(), "warnings": [f"Search plan built by rules (LLM failed: {str(e)[:80]})"]}
    if not plan.must_match_terms:
        plan.must_match_terms = [w for w in re.findall(r"[a-z]+", req["role"].lower()) if len(w) > 2]
    return {"plan": plan.model_dump()}


def route_after_plan(state: ScoutState) -> str:
    return "approve_plan" if settings().approve_plan else "fetch_postings"


def approve_plan(state: ScoutState) -> dict:
    """Optional 2nd pause: the user can edit the plan before any API call is made."""
    edited = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if isinstance(edited, dict) and edited:
        plan = {**state["plan"], **{k: v for k, v in edited.items() if k in SearchPlan.model_fields}}
        return {"plan": SearchPlan.model_validate(plan).model_dump(), "assumptions": ["Search plan edited by user."]}
    return {}


# ---------------------------------------------------------------- 4. fetch (tool calling)
FETCH_SYS = """You are a job-search operator. Call the `search_jobs` tool to fetch postings for the plan.
Make one call per title variant (max 3 calls). Use the plan's location, country and max_age_days. Do not answer
in prose - only call the tool."""


def _dedupe(existing: list[dict], new: list[dict]) -> list[dict]:
    seen_id = {p["id"] for p in existing}
    seen_key = {(re.sub(r"\W", "", p["title"].lower()), p["company"].lower(), p["location"].lower()) for p in existing}
    out = list(existing)
    for p in new:
        key = (re.sub(r"\W", "", p["title"].lower()), p["company"].lower(), p["location"].lower())
        if p["id"] in seen_id or key in seen_key or not p["title"]:
            continue
        seen_id.add(p["id"]); seen_key.add(key); out.append(p)
    return out


def fetch_postings(state: ScoutState) -> dict:
    plan, s = state["plan"], settings()
    warnings: list[str] = []
    calls: list[dict] = []
    try:  # the MODEL decides how to call the tool
        llm = get_llm().bind_tools([search_jobs])
        ai = llm.invoke([SystemMessage(FETCH_SYS), HumanMessage(f"Plan: {plan}")])
        calls = [tc["args"] for tc in (ai.tool_calls or []) if tc["name"] == "search_jobs"][:3]
    except Exception as e:  # noqa: BLE001
        warnings.append(f"Model tool-calling failed ({str(e)[:80]}); using plan directly.")
    if not calls:
        if not warnings:
            warnings.append("Model made no tool call; using plan directly.")
        calls = [{"query": t} for t in plan["title_variants"][:3]]
    per_call = max(10, min(plan["target_postings"] * 2, s.max_postings) // max(len(calls), 1))
    postings, sources = list(state.get("postings", [])), []
    for args in calls:
        args = {"query": args.get("query") or plan["title_variants"][0],
                "location": plan["location"], "country": plan["country"],
                "max_results": per_call, "max_age_days": plan["max_age_days"]}  # plan is authoritative
        res = search_jobs.invoke(args)
        warnings += [f"Jobs API: {e}" for e in res["errors"]]
        if res["source"]:
            sources.append(res["source"])
        terms = plan["must_match_terms"]
        rel = [p for p in res["postings"] if not terms or any(t in p["title"].lower() for t in terms)]
        postings = _dedupe(postings, rel)
    postings = postings[: s.max_postings]
    return {"postings": postings, "sources": sorted(set(sources)), "warnings": warnings}


def route_enough(state: ScoutState) -> str:
    s = settings()
    if len(state.get("postings", [])) >= s.min_postings or state.get("broaden_count", 0) >= s.max_broaden:
        return "analyse"
    return "broaden"


def broaden(state: ScoutState) -> dict:
    plan, req, n = dict(state["plan"]), state["request"], state.get("broaden_count", 0) + 1
    if n == 1:  # 1st retry: looser titles + longer window
        plan["title_variants"] = list(dict.fromkeys([req["role"], *plan["title_variants"]]))
        plan["max_age_days"] = max(plan["max_age_days"], 60)
        what = "dropped seniority from titles and widened the date window to 60 days"
    else:  # 2nd retry: wider geography + longest window
        plan["location"] = ""
        plan["max_age_days"] = 90
        what = "searched the whole country (dropped city/state) with a 90-day window"
    return {"plan": plan, "broaden_count": n,
            "warnings": [f"Only {len(state.get('postings', []))} postings found; broadening (retry {n}/2): {what}."]}


# ---------------------------------------------------------------- 5. batched analysis (parallel via Send)
def fan_out(state: ScoutState):
    posts, bs = state.get("postings", []), settings().batch_size
    if not posts:
        return "build_facts"
    return [Send("analyse_batch", {"batch": posts[i:i + bs], "idx": i // bs}) for i in range(0, len(posts), bs)]


EXTRACT_SYS = """You extract hard skills from job postings. For EACH posting return {id, relevant, skills}.
relevant=false if the posting is clearly NOT the target role. skills = up to 8 concrete skills/tools/
technologies explicitly requested (e.g. Python, SQL, Power BI). No soft skills, no generic words."""
FALLBACK_VOCAB = ["python", "sql", "excel", "power bi", "tableau", "java", "javascript", "typescript", "react",
                  "node.js", "aws", "azure", "gcp", "docker", "kubernetes", "spark", "postgresql", "postgres", "mysql",
                  "mongodb", "git", "c++", "c#", ".net", "go", "rust", "machine learning", "statistics", "looker",
                  "dbt", "airflow", "r", "pandas", "snowflake", "scala", "ci/cd", "rest"]


def _fallback_skills(text: str) -> list[str]:
    low = text.lower()
    return [v for v in FALLBACK_VOCAB if re.search(r"(?<![\w+#.])" + re.escape(v) + r"(?![\w+#])", low)]


def analyse_batch(payload: dict) -> dict:
    batch = payload["batch"]
    ids = {p["id"] for p in batch}
    body = "\n\n".join(f"[{p['id']}] {p['title']} @ {p['company']}\n{p['description'][:350]}" for p in batch)
    try:
        res = structured(BatchExtraction, EXTRACT_SYS, f"Role target: see titles.\nPostings:\n{body}")
        got = {i.id: i for i in res.items if i.id in ids}
        skills = {pid: got[pid].skills for pid in got}
        irrelevant = [pid for pid in got if not got[pid].relevant]
        for p in batch:  # LLM skipped some postings -> deterministic fallback for just those
            if p["id"] not in got:
                skills[p["id"]] = _fallback_skills(p["description"])
        return {"batch_results": [{"skills": skills, "irrelevant": irrelevant, "fallback": False}]}
    except Exception:  # noqa: BLE001
        return {"batch_results": [{"skills": {p["id"]: _fallback_skills(p["description"]) for p in batch},
                                   "irrelevant": [], "fallback": True}],
                "warnings": [f"Batch {payload['idx']}: LLM extraction failed, used keyword fallback for skills."]}


# ---------------------------------------------------------------- 5b. merge + compute facts (all numbers come from here)
def build_facts(state: ScoutState) -> dict:
    posts = state.get("postings", [])
    skills_by_post: dict[str, list[str]] = {}
    irrelevant: set[str] = set()
    for r in state.get("batch_results", []):
        skills_by_post.update(r["skills"]); irrelevant.update(r["irrelevant"])
    posts = [p for p in posts if p["id"] not in irrelevant]
    n = len(posts)
    req = state["request"]
    sal = an.salary_stats(posts, {"in": "INR", "us": "USD", "gb": "GBP"}.get(req.get("country", ""), ""))
    rec = an.recency(posts)
    emps = an.top_employers(posts)
    skills = an.count_skills({p["id"]: skills_by_post.get(p["id"], []) for p in posts})
    urls = lambda pred: [p["url"] for p in posts if p["url"] and pred(p)][:3]  # noqa: E731
    facts: list[dict] = []
    if n:
        txt = f"{n} relevant postings were analysed"
        if rec.get("n_dated"):
            txt += f"; {rec['within_7d']} posted in the last 7 days and {rec['within_30d']} in the last 30 (median age {rec['median_age_days']} days)"
        facts.append({"id": "demand", "text": txt + ".", "n": n, "urls": urls(lambda p: True)})
    if emps:
        top = ", ".join(f"{c} ({k})" for c, k in emps[:5])
        facts.append({"id": "employers", "text": f"Top hiring employers: {top}.",
                      "n": sum(k for _, k in emps[:5]), "urls": urls(lambda p: p["company"] == emps[0][0])})
    if sal["n"]:
        facts.append({"id": "pay", "text": (f"Median annual pay is {sal['currency']} {sal['median']:,} (middle 50%: "
                      f"{sal['p25']:,}-{sal['p75']:,}) across {sal['n']} postings that disclose pay."
                      if sal["n"] >= 3 else f"Only {sal['n']} posting(s) disclose pay (about {sal['currency']} {sal['median']:,} per year) - too few for a band."),
                      "n": sal["n"], "urls": urls(lambda p: an.annual_salary(p)[0] is not None)})
    if n:
        facts.append({"id": "disclosure", "text": f"{sal['n']} of {n} postings ({sal.get('disclosed_share', 0):.0%}) disclose pay"
                      + (f"; {sal['other_currency_excluded']} in other currencies were excluded." if sal.get("other_currency_excluded") else "."),
                      "n": n, "urls": []})
    if skills:
        facts.append({"id": "skills", "text": "Most requested skills (counted once per posting): "
                      + ", ".join(f"{s} ({c})" for s, c in skills[:8]) + ".",
                      "n": sum(1 for p in posts if skills_by_post.get(p["id"])), "urls": []})
    for f in facts:
        f["confidence"] = an.confidence(f["n"], n)
    return {"facts": {"n": n, "salary": sal, "recency": rec, "employers": emps, "skills": skills, "items": facts},
            "postings": posts}


# ---------------------------------------------------------------- 6. write the structured brief
BRIEF_SYS = """You are a labour-market analyst writing for a customer success manager.
Use ONLY the facts supplied; never invent numbers. Write:
- summary: 2-3 sentences.
- takeaways: for the fact ids given, one sentence of interpretation each (no new numbers).
- suggested_job_title: the best job-ad title for this market.
- top_skills: 3-8 skills chosen ONLY from the supplied skill list.
- outlook: Favourable (plenty of talent vs demand), Competitive (many employers chase the same profile),
  Hard to fill (scarce talent / high demand); plus a one-line reason grounded in the facts.
Return JSON with real content, never the words "string" or a copy of these instructions. Example shape:
{"summary": "The Bangalore market shows 84 recent postings led by a few large employers. Pay is rarely disclosed.",
 "takeaways": [{"fact_id": "demand", "takeaway": "Demand is steady and recent."}],
 "suggested_job_title": "Data Analyst", "top_skills": ["SQL", "Python", "Excel"],
 "rationale": "These skills appear in most postings.", "outlook": "Competitive",
 "outlook_reason": "Many employers hire for the same profile and few disclose pay."}"""


def write_brief(state: ScoutState, config: RunnableConfig, store: BaseStore) -> dict:
    s, req, F = settings(), state["request"], state["facts"]
    n, sal = F["n"], F["salary"]
    skills = [k for k, _ in F["skills"]]
    warnings: list[str] = []
    llm_out: LLMBrief | None = None
    if n:
        fact_lines = "\n".join(f"- {f['id']}: {f['text']}" for f in F["items"])
        try:
            llm_out = structured(LLMBrief, BRIEF_SYS,
                                 f"Role: {req['role']} | Location: {req['location']}\nFacts:\n{fact_lines}\n"
                                 f"Skill list: {skills}\nTarget postings was {state['plan']['target_postings']}; found {n}.")
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Brief written by template (LLM failed: {str(e)[:80]}).")
    take = {t.fact_id: t.takeaway for t in (llm_out.takeaways if llm_out else [])}
    insights = [Insight(text=(f["text"] + (" " + take[f["id"]] if take.get(f["id"]) else "")).strip(),
                        confidence=f["confidence"], postings_behind=f["n"], evidence_urls=f["urls"])
                for f in F["items"]]
    if not n:
        insights = [Insight(text="No relevant postings were found for this request, so no market claims are made.",
                            confidence="Low", postings_behind=0)]
    top_skills = [x for x in (llm_out.top_skills if llm_out else []) if x in skills] or skills[:6]
    # deterministic outlook fallback (documented heuristic)
    if llm_out and n < s.min_postings and llm_out.outlook == "Favourable":
        # guardrail: a thin sample cannot support "plenty of talent"; downgrade and say why
        outlook = HiringOutlook(label="Hard to fill", reason=f"Only {n} matching postings, so evidence is thin; "
                                "treat as a niche/scarce market until confirmed.")
        warnings.append("Model's 'Favourable' outlook overridden: too few postings to support it.")
    elif llm_out:
        outlook = HiringOutlook(label=llm_out.outlook, reason=llm_out.outlook_reason)
    else:
        label = "Hard to fill" if n < s.min_postings else "Competitive"
        outlook = HiringOutlook(label=label, reason=(f"Only {n} matching postings found - thin or niche market." if n < s.min_postings
                                                     else f"{n} postings from many employers suggest competition for talent (rule-based)."))
    suggested = (llm_out.suggested_job_title if llm_out else "") or f"{req['seniority']} {req['role']}".strip()
    qa = state.get("qa", [])
    notes = RunNotes(questions_asked=[x["question"] for x in qa], answers_given=[x["answer"] for x in qa],
                     postings_fetched=len(state.get("postings", [])), postings_analysed=n,
                     sources=sorted(set(state.get("sources", []))), broaden_rounds=state.get("broaden_count", 0),
                     assumptions=state.get("assumptions", []),
                     warnings=list(dict.fromkeys(state.get("warnings", []) + warnings)))
    if n and sal["n"] == 0:
        notes.warnings.append("No posting disclosed usable salary data; no pay band is reported.")
    brief = MarketBrief(
        role=req["role"], location=req["location"] or "(unspecified)",
        summary=(llm_out.summary if llm_out else f"Found {n} relevant postings for {req['role']} in {req['location']}."),
        insights=insights,
        recommendations=Recommendations(
            suggested_job_title=suggested, top_skills=top_skills, rationale=(llm_out.rationale if llm_out else ""),
            salary_band=SalaryBand(currency=sal.get("currency", ""), median=sal.get("median"), p25=sal.get("p25"),
                                   p75=sal.get("p75"), n_with_salary=sal["n"])),
        hiring_outlook=outlook, run_notes=notes)
    uid = config.get("configurable", {}).get("user_id", "default")
    if sal.get("currency"):
        store.put(("prefs", uid), "profile", {"currency": sal["currency"]})
    from .render import to_markdown
    return {"brief": brief.model_dump(), "brief_md": to_markdown(brief)}
