import os
import sqlite3
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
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

    return builder.compile(checkpointer=checkpointer)


graph = build_graph()


def run() -> None:
    conn      = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    g         = build_graph(checkpointer=SqliteSaver(conn))
    thread_id = str(uuid4())
    config    = {"configurable": {"thread_id": thread_id}}

    if not MCP_SERVER_PATH.exists():
        print(f"[BundleIQ] WARNING: MCP server not found at {MCP_SERVER_PATH}")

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
