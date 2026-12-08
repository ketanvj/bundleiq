"""
bundleiq/agent.py  (starter)
------------------------------
Session 12b: Persistent Memory with SqliteSaver.

Session 12b adds one change to the graph setup: replace the in-memory default
with a SqliteSaver so conversations survive restarts.

1 TODO in this file:

  TODO 1 — replace `build_graph()` call in run() with SqliteSaver checkpointer
            so the graph persists state across CLI restarts.

Hint:
    conn  = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    saver = SqliteSaver(conn)
    g     = build_graph(checkpointer=saver)

The `graph` module-level variable must stay as `build_graph()` (no checkpointer)
so LangGraph Studio can load it without a checkpointer.

Quick self-test after TODO 1:
  cd s12b/solution/
  python -m pytest ../tests/ -v
"""
import sqlite3
from uuid import uuid4

# TODO 1: import SqliteSaver
# from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph.graph import END, START, StateGraph

from .config import CHECKPOINT_DB, MCP_SERVER_PATH
from .nodes import (
    call_compliance_agent,
    call_plans_agent,
    call_promotions_agent,
    classify,
    decline,
    escalate,
    route_supervisor,
)
from .state import BundleIQState


def build_graph(checkpointer=None):
    builder = StateGraph(BundleIQState)

    builder.add_node("classify",              classify)
    builder.add_node("call_plans_agent",      call_plans_agent)
    builder.add_node("call_promotions_agent", call_promotions_agent)
    builder.add_node("call_compliance_agent", call_compliance_agent)
    builder.add_node("escalate",              escalate)
    builder.add_node("decline",               decline)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_supervisor, {
        "call_plans_agent":      "call_plans_agent",
        "call_promotions_agent": "call_promotions_agent",
        "escalate":              "escalate",
        "decline":               "decline",
    })

    builder.add_edge("call_plans_agent",      "call_compliance_agent")
    builder.add_edge("call_promotions_agent", "call_compliance_agent")
    builder.add_edge("call_compliance_agent", END)
    builder.add_edge("escalate",              END)
    builder.add_edge("decline",               END)

    return builder.compile(checkpointer=checkpointer)  # None = no checkpointer, Studio-safe


graph = build_graph()


def run() -> None:
    # -------------------------------------------------------------------------
    # TODO 1 of 1 — use SqliteSaver for persistent memory
    # -------------------------------------------------------------------------
    # Replace the in-memory graph below with one that uses SqliteSaver so the
    # conversation history survives CLI restarts.
    #
    # Steps:
    #   1. Create a sqlite3 connection to CHECKPOINT_DB
    #   2. Create a SqliteSaver from that connection
    #   3. Pass it to build_graph(checkpointer=saver)
    #
    # The thread_id and config below are already provided — just replace `g`:
    # -------------------------------------------------------------------------
    raise NotImplementedError("TODO 1: replace build_graph() with SqliteSaver checkpointer in run()")

    # ---- provided code (do not change) ----
    thread_id = str(uuid4())
    config    = {"configurable": {"thread_id": thread_id}}

    if not MCP_SERVER_PATH.exists():
        print(f"[BundleIQ] WARNING: MCP server not found at {MCP_SERVER_PATH}")

    print(f"[BundleIQ] Session: {thread_id}")
    print(f"[BundleIQ] Checkpoints stored in: {CHECKPOINT_DB}")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "bye"}:
            break
        result = g.invoke(
            {"customer_message": user_input, "response": "", "specialist": "", "retrieved_docs": [], "compliance_status": ""},
            config=config,
        )
        print(f"\n[Route: {result.get('query_type','?')} -> {result.get('specialist','?')}]")
        print(f"\nBundleIQ: {result['response']}")


if __name__ == "__main__":
    run()
