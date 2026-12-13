"""Tiny FastAPI server: serves the HTML/CSS test UI and runs the graph in background threads.
Run: uv run uvicorn talent_market_scout.server:app --port 8000   (or: uv run scout-ui)"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

from .config import init_observability, settings
from .graph import build_graph

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Talent Market Scout")
graph = build_graph()  # one MemorySaver + Store for the process: paused threads stay resumable
runs: dict[str, dict] = {}  # thread_id -> {"steps": [...], "running": bool, "error": str|None}


class RunReq(BaseModel):
    role: str
    location: str = ""
    seniority: str = ""
    work_mode: str = ""
    currency: str = ""


class ResumeReq(BaseModel):
    thread_id: str
    resume: list[str] | dict | bool | str


def _drive(thread_id: str, payload) -> None:
    cfg = {"configurable": {"thread_id": thread_id, "user_id": "ui-user"}}
    r = runs[thread_id]
    r.update(running=True, error=None)
    try:
        for ev in graph.stream(payload, cfg, stream_mode="updates"):
            r["steps"] += [n for n in ev if n != "__interrupt__"]
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"
    finally:
        r["running"] = False


def _start(thread_id: str, payload) -> None:
    threading.Thread(target=_drive, args=(thread_id, payload), daemon=True).start()


@app.post("/api/run")
def run(req: RunReq):
    tid = str(uuid.uuid4())
    runs[tid] = {"steps": [], "running": True, "error": None}
    _start(tid, {"user_input": req.model_dump()})
    return {"thread_id": tid}


@app.post("/api/resume")
def resume(req: ResumeReq):
    if req.thread_id not in runs:
        raise HTTPException(404, "unknown thread")
    if runs[req.thread_id]["running"]:
        raise HTTPException(409, "already running")
    runs[req.thread_id]["running"] = True
    _start(req.thread_id, Command(resume=req.resume))
    return {"ok": True}


@app.get("/api/status/{thread_id}")
def status(thread_id: str):
    r = runs.get(thread_id)
    if not r:
        raise HTTPException(404, "unknown thread")
    out = {"steps": r["steps"], "error": r["error"], "state": "running" if r["running"] else "idle"}
    out["next"] = list(graph.get_state({"configurable": {"thread_id": thread_id}}).next)  # node(s) about to run / paused at
    if not r["running"]:
        snap = graph.get_state({"configurable": {"thread_id": thread_id}})
        ints = [i.value for t in snap.tasks for i in t.interrupts]
        if ints:
            out.update(state="paused", interrupt=ints[0])
        elif snap.values.get("brief"):
            out.update(state="done", brief=snap.values["brief"], brief_md=snap.values["brief_md"])
        elif r["error"]:
            out["state"] = "error"
    return out


@app.get("/api/config")
def config():
    s = settings()
    return {"llm": f"{s.llm_provider}:{s.ollama_model if s.llm_provider == 'ollama' else s.openai_model}",
            "metricai": init_observability(), "jobs": "Adzuna" if s.adzuna_id else "Arbeitnow+Remotive (keyless)",
            "approve_plan": s.approve_plan}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
