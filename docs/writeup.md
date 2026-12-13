# Talent Market Scout - write-up

**Architecture.** An explicit LangGraph `StateGraph` over a typed `ScoutState`. Nodes: intake, clarity_check,
ask_user, plan_search, (approve_plan), fetch_postings, broaden, analyse_batch, build_facts, write_brief. Routing
decisions live in conditional edges: *clear?* and *enough postings?* (which also triggers the parallel `Send`
fan-out). I split work so the LLM does language tasks (triage, plan, tool selection, skill extraction, narrative)
while code does arithmetic (salary quartiles, counts, recency, confidence). That makes each number traceable to postings.

**Human-in-the-loop.** `ask_user` calls `interrupt()` with 1-3 questions; the run is checkpointed (`MemorySaver`) and
resumes on the same `thread_id` via `Command(resume=answers)`, re-entering `clarity_check` with the answers merged.
Nothing with side effects runs before the interrupt (nodes re-execute from their start on resume). Vague answers are
recorded as assumptions, and after 2 rounds the agent proceeds. An optional second pause lets the user edit the search plan.

**Failure modes (honest).** (1) The small local model sometimes returns schema placeholders or empty JSON; I validate,
retry once, then fall back to rules/templates and log it in run notes. (2) Keyless job sources return little relevant data
for non-EU locations, so briefs can be thin: the agent says so and caps confidence rather than inventing. (3) Skill
extraction reads only a description prefix. (4) The outlook label is a judgement the LLM makes from few facts; I added a
guardrail but it is still the least rigorous output. (5) Salary period/currency detection is heuristic. (6) State is in memory.

**What's next.** Persistent checkpointer/store (SQLite/Postgres), full-description skill extraction with embeddings-based
skill merging, a calibrated outlook using postings-per-employer and time-to-fill proxies, an eval set of labelled briefs,
more job sources, and a deployed demo.
