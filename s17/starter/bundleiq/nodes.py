"""
bundleiq/nodes.py — S17
------------------------
S17 nodes — identical to S16 except:
  1. All config imported from settings (Pydantic) instead of bare constants
  2. _sanitise_output() applied to every LLM response before returning to caller

Output sanitisation catches signs that the LLM response was hijacked —
either through prompt injection in retrieved documents or via a crafted user
message that survived the input guard. It is a defence-in-depth layer: the
input guard blocks most injection; sanitisation is the last line before the
response reaches the user.
"""
import re
import sqlite3
from typing import Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

from .compliance import tier2_compliance_check
from .config import (
    CLASSIFY_SYSTEM,
    DB_PATH,
    DECLINE_RESPONSE,
    ESCALATE_RESPONSE,
    GUARD_BLOCKED_RESPONSE,
    GUARD_INJECTION_PHRASES,
    GUARD_PII_PATTERNS,
    GUARD_PII_RESPONSE,
    PLANS_SYSTEM_PROMPT,
    PROMOTIONS_SYSTEM_PROMPT,
    settings,
)
from .guards import _sanitise_output
from .state import BundleIQState
from . import tools as _tools
from .tools import _run_tool, classifier_llm, llm

_stream_callback: Optional[Callable[[str], None]] = None

_pii_compiled       = [re.compile(p)               for p in GUARD_PII_PATTERNS]
_injection_compiled = [re.compile(p, re.IGNORECASE) for p in GUARD_INJECTION_PHRASES]

SAFE_COMPLIANCE_RESPONSE = (
    "TeleConnect offers a range of mobile, broadband, and bundle plans with competitive pricing. "
    "Coverage and pricing may vary by location and plan availability.\n\n"
    "BundleIQ | TeleConnect India"
)

BUNDLEIQ_BANNED_PHRASES = [
    "guaranteed coverage",
    "guaranteed signal",
    "100% coverage",
    "coverage guaranteed",
    "no dead zones",
    "guaranteed network",
]


# ---------------------------------------------------------------------------
# Input guard (unchanged from S16, now uses settings)
# ---------------------------------------------------------------------------

@traceable(name="input_guard")
def guard(state: BundleIQState) -> dict:
    msg   = state.get("customer_message", "")
    lower = msg.lower()
    for pattern in _pii_compiled:
        if pattern.search(msg):
            return {"blocked_reason": "pii", "response": GUARD_PII_RESPONSE}
    for pattern in _injection_compiled:
        if pattern.search(lower):
            return {"blocked_reason": "injection", "response": GUARD_BLOCKED_RESPONSE}
    return {"blocked_reason": ""}


def blocked(state: BundleIQState) -> dict:
    return {}


def route_guard(state: BundleIQState) -> str:
    return "blocked" if state.get("blocked_reason") else "classify"


# ---------------------------------------------------------------------------
# Specialist agent helpers — now with _sanitise_output applied
# ---------------------------------------------------------------------------

def _agent_respond(state: BundleIQState, system_prompt: str, label: str) -> dict:
    history  = state.get("history", [])
    messages = [SystemMessage(content=system_prompt)]
    for turn in history:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))
    try:
        result = _tools.llm_with_tools.invoke(messages)
        if result.tool_calls:
            messages.append(result)
            for tc in result.tool_calls:
                tool_output = _run_tool(tc["name"], **tc["args"])
                print(f"[BundleIQ] {label} MCP: {tc['name']}({tc['args']}) -> {str(tool_output)[:80]}")
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
            if _stream_callback is not None:
                response_text = ""
                for chunk in llm.stream(messages):
                    if chunk.content:
                        response_text += chunk.content
                        _stream_callback(chunk.content)
            else:
                response_text = llm.invoke(messages).content
        else:
            response_text = result.content
    except Exception as e:
        print(f"[BundleIQ] {label} LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

    # S17: sanitise output before returning
    response_text = _sanitise_output(response_text)

    return {
        "response": response_text,
        "history":  history + [
            {"role": "user",      "content": state["customer_message"]},
            {"role": "assistant", "content": response_text},
        ],
    }


def _plans_respond(state: BundleIQState) -> dict:
    return _agent_respond(state, PLANS_SYSTEM_PROMPT, "Plans Agent")


def _promotions_respond(state: BundleIQState) -> dict:
    return _agent_respond(state, PROMOTIONS_SYSTEM_PROMPT, "Promotions Agent")


from langgraph.graph import END, StateGraph


def create_plans_agent():
    builder = StateGraph(BundleIQState)
    builder.add_node("respond", _plans_respond)
    builder.set_entry_point("respond")
    builder.add_edge("respond", END)
    return builder.compile()


def create_promotions_agent():
    builder = StateGraph(BundleIQState)
    builder.add_node("respond", _promotions_respond)
    builder.set_entry_point("respond")
    builder.add_edge("respond", END)
    return builder.compile()


_plans_agent      = create_plans_agent()
_promotions_agent = create_promotions_agent()


# ---------------------------------------------------------------------------
# Supervisor nodes
# ---------------------------------------------------------------------------

def classify(state: BundleIQState) -> dict:
    messages = [SystemMessage(content=CLASSIFY_SYSTEM)]
    for turn in state.get("history", [])[-2:]:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))
    try:
        result     = classifier_llm.invoke(messages)
        query_type = result.content.strip().upper()
        if query_type not in {"PLANS", "PROMOTIONS", "COMPLEX", "OUT_OF_SCOPE"}:
            query_type = "PLANS"
    except Exception as e:
        print(f"[BundleIQ] Supervisor classification error: {e}")
        query_type = "PLANS"
    return {"query_type": query_type}


def call_plans_agent(state: BundleIQState) -> dict:
    print("[BundleIQ] Supervisor -> Plans Agent")
    result = _plans_agent.invoke({
        "customer_message":  state["customer_message"],
        "history":           state.get("history", []),
        "response":          "",
        "query_type":        state.get("query_type", "PLANS"),
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
        "blocked_reason":    "",
        "trai_citations":    [],
    })
    return {
        "response":   result["response"],
        "history":    result.get("history", state.get("history", [])),
        "specialist": "plans_agent",
    }


def call_promotions_agent(state: BundleIQState) -> dict:
    print("[BundleIQ] Supervisor -> Promotions Agent")
    result = _promotions_agent.invoke({
        "customer_message":  state["customer_message"],
        "history":           state.get("history", []),
        "response":          "",
        "query_type":        state.get("query_type", "PROMOTIONS"),
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
        "blocked_reason":    "",
        "trai_citations":    [],
    })
    return {
        "response":   result["response"],
        "history":    result.get("history", state.get("history", [])),
        "specialist": "promotions_agent",
    }


def call_tier2_compliance_agent(state: BundleIQState) -> dict:
    draft      = state.get("response", "")
    query_type = state.get("query_type", "PLANS")
    if not draft:
        return {"compliance_status": "COMPLIANT", "trai_citations": []}
    passed, verdict, citations = tier2_compliance_check(draft, query_type, llm)
    return {"compliance_status": verdict, "trai_citations": citations}


def escalate(state: BundleIQState) -> dict:
    history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": ESCALATE_RESPONSE},
    ]
    return {"response": ESCALATE_RESPONSE, "history": history, "specialist": "escalated"}


def decline(state: BundleIQState) -> dict:
    history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": DECLINE_RESPONSE},
    ]
    return {"response": DECLINE_RESPONSE, "history": history, "specialist": "declined"}


def route_supervisor(state: BundleIQState) -> str:
    qt = state.get("query_type", "PLANS")
    if qt == "PROMOTIONS":
        return "call_promotions_agent"
    if qt == "COMPLEX":
        return "escalate"
    if qt == "OUT_OF_SCOPE":
        return "decline"
    return "call_plans_agent"
