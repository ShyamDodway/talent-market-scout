# Talent Market Scout

A human-in-the-loop **LangGraph + LangChain** agent that turns a hiring request ("Data Analyst, Bangalore")
into an evidence-backed talent-market brief (JSON + Markdown): demand, pay, skills, outlook.

## Setup
```bash
uv sync
cp .env.example .env        # then edit
ollama serve                # default LLM: qwen3-4b-40k:latest (no API key needed)
```
`.env` keys: `LLM_PROVIDER` (`ollama` | `openai`), `OLLAMA_MODEL`, `OPENAI_API_KEY`/`OPENAI_MODEL`,
`ADZUNA_APP_ID`/`ADZUNA_APP_KEY` (free: https://developer.adzuna.com), `METRICAI_API_KEY`,
optional `APPROVE_PLAN=1` (second pause to approve/edit the search plan), `TARGET_POSTINGS`, `MIN_POSTINGS`, `BATCH_SIZE`.

## Run
```bash
uv run scout-ui                                   # web UI at http://127.0.0.1:8000 (plain HTML/CSS)
uv run scout --role "Data Analyst" --location Bangalore --save samples/clear_data_analyst_bangalore
uv run scout --role Engineer --location Texas     # asks questions in the terminal
```

## Architecture
`intake -> clarity_check -(unclear)-> ask_user [interrupt] -> clarity_check ... -> plan_search -> [approve_plan] ->
fetch_postings -(too few, <=2x)-> broaden -> fetch_postings ... -> analyse_batch (parallel Send) -> build_facts -> write_brief`

| Piece | Where | Notes |
|---|---|---|
| Typed state | `nodes.ScoutState` | every field documented in the class docstring; lists that fan in use `operator.add` reducers |
| Decision 1: clarify or skip | `clarity_check` + `route_after_clarity` | LLM verdict, rule-based fallback; capped at 2 rounds so a vague user cannot loop forever |
| Pause/resume | `ask_user` -> `interrupt()`; resume with `Command(resume=answers)` | `MemorySaver` checkpoint, same `thread_id` |
| Tool calling | `tools.search_jobs` (`@tool`), bound with `bind_tools` in `fetch_postings` | model chooses the calls; plan is authoritative for location/dates; deterministic fallback if the model emits no call |
| Decision 2: enough postings? | `_after_fetch` / `route_enough` | broaden twice max (drop seniority + 60d, then whole country + 90d), then continue and say so |
| Batched analysis | `fan_out` -> `Send("analyse_batch")` | postings split into batches (default 12), skills merged via alias table, counted once per posting |
| Numbers | `analysis.py` | salary median/quartiles, disclosure share, recency, employers are **computed in code**, never by the LLM |
| Structured output | `schemas.py`, `llm_utils.structured` | schema-bound call, JSON-repair retry, validators reject placeholder text, template fallback |
| Long-term memory | `InMemoryStore`, namespace `("prefs", user_id)` | remembers currency across runs in one process |
| Observability | `config.init_observability` | MetricAI (`auto_instrument`) when `LLM_PROVIDER=openai`. **Not wired for Ollama** (unsupported) |

Confidence tags (per insight, by number of postings behind it): **High** >= 30, **Medium** 10-29, **Low** < 10.
Hiring outlook: chosen by the LLM from the supplied facts; a guardrail downgrades "Favourable" when fewer than
`MIN_POSTINGS` postings were found.

## Known limitations
- Without Adzuna keys the agent falls back to Arbeitnow + Remotive: mostly EU/remote roles, almost no salary data, and
  nothing for e.g. Bangalore. Use Adzuna keys for meaningful results.
- A 4B local model is slow (minutes per run) and sometimes echoes schemas; validators and fallbacks catch this and say so in run notes.
- Salaries: hourly/monthly are annualised heuristically; one currency per brief (others excluded and counted).
- The checkpointer/store are in-memory: a server restart loses paused runs and saved preferences.
- Skill extraction is limited to the first ~350 characters of each posting description.
