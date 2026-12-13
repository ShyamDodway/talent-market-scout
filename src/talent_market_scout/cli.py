"""CLI runner: `uv run scout --role "Data Analyst" --location Bangalore`. Handles the pause in the terminal."""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from .config import init_observability
from .graph import build_graph


def run(user_input: dict, answer_fn=None, save_dir: str | None = None, user_id: str = "default") -> dict:
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": user_id}}
    payload = {"user_input": user_input}
    while True:
        for ev in graph.stream(payload, cfg, stream_mode="updates"):
            for node in ev:
                if node != "__interrupt__":
                    print(f"  done: {node}")
        snap = graph.get_state(cfg)
        pending = [i for t in snap.tasks for i in t.interrupts]
        if not pending:
            break
        info = pending[0].value
        if info["type"] == "clarify":
            print("\nThe agent needs clarification:")
            answers = [answer_fn(q) if answer_fn else input(f"  ? {q}\n    > ") for q in info["questions"]]
            payload = Command(resume=answers)
        else:
            payload = Command(resume=True)
    out = graph.get_state(cfg).values
    if save_dir:
        d = Path(save_dir); d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(out["brief"], indent=2), encoding="utf-8")
        (d / "brief.md").write_text(out["brief_md"], encoding="utf-8")
        qa = out.get("qa", [])
        (d / "questions.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    return out


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", default="")
    ap.add_argument("--seniority", default="")
    ap.add_argument("--currency", default="")
    ap.add_argument("--save", help="directory to write brief.json / brief.md / questions.json")
    ap.add_argument("--answers", nargs="*", help="pre-supplied answers to clarifying questions (non-interactive)")
    a = ap.parse_args()
    print("observability:", init_observability())
    it = iter(a.answers or [])
    out = run({"role": a.role, "location": a.location, "seniority": a.seniority, "currency": a.currency},
              answer_fn=(lambda q: next(it, "")) if a.answers is not None else None, save_dir=a.save)
    print("\n" + out["brief_md"])
