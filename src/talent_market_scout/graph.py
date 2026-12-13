"""Graph assembly. MemorySaver checkpoints every step so an interrupt() can be resumed on the same thread_id."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes as n


def build_graph(checkpointer=None, store=None):
    g = StateGraph(n.ScoutState)
    for name, fn in [("intake", n.intake), ("clarity_check", n.clarity_check), ("ask_user", n.ask_user),
                     ("plan_search", n.plan_search), ("approve_plan", n.approve_plan),
                     ("fetch_postings", n.fetch_postings), ("broaden", n.broaden),
                     ("analyse_batch", n.analyse_batch), ("build_facts", n.build_facts),
                     ("write_brief", n.write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "clarity_check")
    g.add_conditional_edges("clarity_check", n.route_after_clarity, ["ask_user", "plan_search"])  # decision 1
    g.add_edge("ask_user", "clarity_check")            # resume -> re-check with the answers in state
    g.add_conditional_edges("plan_search", n.route_after_plan, ["approve_plan", "fetch_postings"])
    g.add_edge("approve_plan", "fetch_postings")
    # decision 2: enough postings? -> parallel analysis, else broaden and fetch again
    g.add_conditional_edges("fetch_postings", _after_fetch, ["broaden", "analyse_batch", "build_facts"])
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_batch", "build_facts")
    g.add_edge("build_facts", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())


def _after_fetch(state):
    """Decision 2 (enough postings?) then, if enough, the parallel Send fan-out for batch analysis."""
    if n.route_enough(state) == "broaden":
        return "broaden"
    return n.fan_out(state)
