"""
BundleIQ S15 agent — same graph as S14, wired to SSE MCP.
No CLI entry point; FastAPI main.py owns the process lifecycle.
"""
from langgraph.graph import END, START, StateGraph

from .nodes import (
    blocked,
    call_compliance_agent,
    call_plans_agent,
    call_promotions_agent,
    classify,
    decline,
    escalate,
    guard,
    route_guard,
    route_supervisor,
)
from .state import BundleIQState


def build_graph(checkpointer=None):
    builder = StateGraph(BundleIQState)

    builder.add_node("guard",                   guard)
    builder.add_node("blocked",                 blocked)
    builder.add_node("classify",                classify)
    builder.add_node("call_plans_agent",        call_plans_agent)
    builder.add_node("call_promotions_agent",   call_promotions_agent)
    builder.add_node("call_compliance_agent",   call_compliance_agent)
    builder.add_node("escalate",                escalate)
    builder.add_node("decline",                 decline)

    builder.add_edge(START, "guard")
    builder.add_conditional_edges("guard", route_guard, {
        "classify": "classify",
        "blocked":  "blocked",
    })
    builder.add_edge("blocked", END)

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


# Module-level graph for LangGraph Studio (MCP server must be running first)
graph = build_graph()
