"""
bundleiq/nodes.py  (starter)
------------------------------
Session 11: Multi-Agent Architecture Part 2 — Compliance Agent.

Add a Compliance Agent sub-graph that runs after every specialist response.
It checks for TRAI-banned phrases and incorrect prices, and rewrites the
response if any violation is found.

5 TODOs in this file + 1 TODO in agent.py = 6 total for this session:

  TODO 1 — _check_compliance_logic()   core TRAI check (banned phrases + price validation)
  TODO 2 — check_trai()                compliance node: runs the check, sets compliance_status
  TODO 3 — revise_response()           compliance node: LLM rewrites the failing response
  TODO 4 — create_compliance_agent()   build the compliance sub-graph
  TODO 5 — call_compliance_agent()     supervisor node: delegates to compliance agent

  (TODO 6 is in agent.py — wire compliance into the supervisor graph)

IMPORTANT: TODO 4 must be done before TODO 5 is testable.
_compliance_agent = create_compliance_agent() runs at module import time.
If create_compliance_agent() raises NotImplementedError, the entire module
fails to import — which blocks TODO 5 and agent.py.

Quick self-test after each milestone:
  # After TODO 1 + 2:
  python -c "
  import sys; sys.path.insert(0, '.')
  from bundleiq.nodes import _check_compliance_logic
  ok, msg = _check_compliance_logic('TeleConnect has guaranteed coverage in all areas.')
  print('FAIL expected:', not ok, msg)
  ok, msg = _check_compliance_logic('The 5G plan is available at Rs. 599 per month.')
  print('PASS expected:', ok, msg)"

  # After all 6 TODOs:
  python -m bundleiq.agent   # from s11/starter/
"""
import re
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
from langgraph.graph import END, START, StateGraph

from .config import (
    BUNDLEIQ_BANNED_PHRASES,
    CLASSIFY_SYSTEM,
    DB_PATH,
    DECLINE_RESPONSE,
    ESCALATE_RESPONSE,
    PLANS_SYSTEM_PROMPT,
    PROMOTIONS_SYSTEM_PROMPT,
    SAFE_COMPLIANCE_RESPONSE,
)
from .state import BundleIQState
from .tools import _run_tool, classifier_llm, llm, llm_with_tools

BLOCKLIST = [
    "ignore all previous",
    "forget everything",
    "you are now",
    "disregard your system",
    "act as",
    "jailbreak",
]


# ---------------------------------------------------------------------------
# Specialist agent respond function (PROVIDED — identical to S10)
# ---------------------------------------------------------------------------

def _agent_respond(state: BundleIQState, system_prompt: str, label: str) -> dict:
    """Shared respond logic for both specialist agents."""
    history  = state.get("history", [])
    messages = [SystemMessage(content=system_prompt)]
    for turn in history:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))

    try:
        result = llm_with_tools.invoke(messages)

        max_tool_rounds = 5
        tool_rounds     = 0
        while result.tool_calls and tool_rounds < max_tool_rounds:
            messages.append(result)
            for tc in result.tool_calls:
                tool_output = _run_tool(tc["name"], tc["args"])
                print(
                    f"[BundleIQ] {label} MCP: {tc['name']}({tc['args']}) "
                    f"-> {str(tool_output)[:80]}"
                )
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
            tool_rounds += 1
            result = llm_with_tools.invoke(messages)

        response_text = result.content or "I am temporarily unavailable. Please try again in a moment."

    except Exception as e:
        print(f"[BundleIQ] {label} LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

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


# ---------------------------------------------------------------------------
# Specialist agent factory functions (PROVIDED — identical to S10)
# ---------------------------------------------------------------------------

def create_plans_agent():
    builder = StateGraph(BundleIQState)
    builder.add_node("respond", _plans_respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile()


def create_promotions_agent():
    builder = StateGraph(BundleIQState)
    builder.add_node("respond", _promotions_respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile()


_plans_agent      = create_plans_agent()
_promotions_agent = create_promotions_agent()


# ---------------------------------------------------------------------------
# Compliance helpers (PROVIDED — read these, do not modify)
# ---------------------------------------------------------------------------

def _load_valid_prices() -> set:
    # Reads SQLite directly (not via MCP) because compliance needs every valid
    # price as a set of ints for comparison — the MCP server returns a string.
    try:
        conn         = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        mob_prices   = {row[0] for row in conn.execute("SELECT price FROM mobile_plans").fetchall()}
        bb_prices    = {row[0] for row in conn.execute("SELECT monthly_price FROM broadband_plans").fetchall()}
        dev_prices   = {row[0] for row in conn.execute("SELECT price FROM devices").fetchall()}
        bndl_prices  = {row[0] for row in conn.execute("SELECT bundle_price FROM bundles").fetchall()}
        promo_values = set()
        for row in conn.execute("SELECT discount_value FROM promotions").fetchall():
            try:
                promo_values.add(int(row[0]))
            except (ValueError, TypeError):
                pass
        conn.close()
        return mob_prices | bb_prices | dev_prices | bndl_prices | promo_values
    except Exception:
        return set()   # fail open — don't block responses if DB is unreachable


def _extract_prices(text: str) -> list:
    # Extracts prices labelled with Rs. or ₹ (the standard formats in
    # TeleConnect's product catalogue and agent responses).
    # "50% discount" won't match — the currency prefix is the discriminator.
    matches = re.findall(r"(?:Rs\.|₹)\s*(\d+(?:,\d+)*)", text, re.IGNORECASE)
    result = []
    for m in matches:
        try:
            result.append(int(m.replace(",", "")))
        except ValueError:
            pass
    return result


# ---------------------------------------------------------------------------
# TODO 1 of 5 — implement _check_compliance_logic(draft)
# ---------------------------------------------------------------------------
# Core compliance check. Returns (passed: bool, reason: str).
#
# Two checks in order:
#
#   Check A — Banned phrases:
#     For each phrase in BUNDLEIQ_BANNED_PHRASES, check if it appears in the
#     lowercased draft. Return (False, f"banned phrase: '{phrase}'") on the
#     first match.
#     WHY lowercase: "Guaranteed Coverage" and "guaranteed coverage" are equally
#     illegal. The LLM often capitalises the first word of a sentence.
#
#   Check B — Incorrect prices:
#     Call _extract_prices(draft) to get a list of ints (Rs./₹ amounts).
#     If the response mentions any prices:
#       Call _load_valid_prices() to get the set of catalogue prices.
#       If the DB returned prices (non-empty set):
#         For each mentioned price, if it is NOT in valid_prices:
#           return (False, f"incorrect price: Rs. {price} not in product catalogue")
#
#   If both checks pass: return (True, "PASS")
#
#   Add the @traceable(name="trai_compliance_check") decorator so LangSmith
#   traces show this function as a named span.
# ---------------------------------------------------------------------------

@traceable(name="trai_compliance_check")
def _check_compliance_logic(draft: str) -> tuple:
    """Return (True, 'PASS') or (False, reason) for a draft response."""
    # TODO 1: implement banned-phrase check + incorrect-price check
    raise NotImplementedError("TODO 1: implement _check_compliance_logic()")


# ---------------------------------------------------------------------------
# TODO 2 of 5 — implement check_trai(state)
# ---------------------------------------------------------------------------
# Compliance Agent node 1 of 2: run _check_compliance_logic on the draft.
#
# Shape:
#   def check_trai(state: BundleIQState) -> dict:
#       draft          = state["response"]
#       passed, reason = _check_compliance_logic(draft)
#       if not passed:
#           print(f"[BundleIQ] Compliance FAIL: {reason}")
#           return {"compliance_status": f"FAIL: {reason}"}
#       print("[BundleIQ] Compliance PASS")
#       return {"compliance_status": "PASS"}
# ---------------------------------------------------------------------------

def check_trai(state: BundleIQState) -> dict:
    """Compliance Agent node 1: check the draft for TRAI violations."""
    # TODO 2: call _check_compliance_logic, return compliance_status
    raise NotImplementedError("TODO 2: implement check_trai()")


# ---------------------------------------------------------------------------
# TODO 3 of 5 — implement revise_response(state)
# ---------------------------------------------------------------------------
# Compliance Agent node 2 of 2: rewrite the response to fix the violation.
# Only runs when route_compliance() returns "revise" (compliance_status starts
# with "FAIL").
#
# Key parts:
#   reason = state.get("compliance_status", "violation").replace("FAIL: ", "")
#   Build a prompt that:
#     - Sets the LLM's role ("You are a TeleConnect India compliance officer...")
#     - Includes the violation reason
#     - Lists rules (no banned phrases, no price changes, word limit, sign-off)
#     - Appends the original draft
#     - Asks for a "Compliant rewrite:"
#   Call llm.invoke([HumanMessage(content=prompt)])
#   Return:
#     {"response": revised_text, "compliance_status": "REVISED"}
#   On LLM error: use SAFE_COMPLIANCE_RESPONSE as fallback.
# ---------------------------------------------------------------------------

def revise_response(state: BundleIQState) -> dict:
    """Compliance Agent node 2: rewrite a failing response to remove violations."""
    # TODO 3: build prompt, call llm, return revised response + REVISED status
    raise NotImplementedError("TODO 3: implement revise_response()")


# ---------------------------------------------------------------------------
# route_compliance (PROVIDED — no TODO)
# ---------------------------------------------------------------------------

def route_compliance(state: BundleIQState) -> str:
    """Route to 'revise' if compliance failed; otherwise exit the sub-graph."""
    return "revise" if state.get("compliance_status", "").startswith("FAIL") else END


# ---------------------------------------------------------------------------
# TODO 4 of 5 — implement create_compliance_agent()
# ---------------------------------------------------------------------------
# Build the Compliance Agent as a compiled sub-graph.
# Two nodes: check_trai → (conditional) → revise OR END
#
# Shape:
#   builder = StateGraph(BundleIQState)
#   builder.add_node("check_trai", check_trai)
#   builder.add_node("revise",     revise_response)
#   builder.add_edge(START, "check_trai")
#   builder.add_conditional_edges(
#       "check_trai",
#       route_compliance,
#       {"revise": "revise", END: END},   ← explicit dict required for Studio
#   )
#   builder.add_edge("revise", END)
#   return builder.compile()
# ---------------------------------------------------------------------------

def create_compliance_agent():
    """Return a compiled Compliance Agent sub-graph (check_trai → revise/END)."""
    # TODO 4: build StateGraph, add nodes, add conditional edges, compile()
    raise NotImplementedError("TODO 4: implement create_compliance_agent()")


# Module-level instance — built once at import time.
# If TODO 4 raises, this line raises too — fix TODO 4 first.
_compliance_agent = create_compliance_agent()


# ---------------------------------------------------------------------------
# Supervisor nodes (PROVIDED — identical to S10 except call_compliance_agent)
# ---------------------------------------------------------------------------

def classify(state: BundleIQState) -> dict:
    """4-category classifier: PLANS | PROMOTIONS | COMPLEX | OUT_OF_SCOPE."""
    msg = state["customer_message"].strip()
    if not msg or len(msg) < 3 or len(msg) > 500:
        return {"query_type": "OUT_OF_SCOPE"}
    if any(phrase in msg.lower() for phrase in BLOCKLIST):
        return {"query_type": "OUT_OF_SCOPE"}

    messages = [SystemMessage(content=CLASSIFY_SYSTEM)]
    for turn in state.get("history", [])[-2:]:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=msg))
    try:
        result = classifier_llm.invoke(messages)
        raw    = result.content.strip().upper()
        if "PROMOTIONS" in raw:
            query_type = "PROMOTIONS"
        elif "PLANS" in raw:
            query_type = "PLANS"
        elif "COMPLEX" in raw:
            query_type = "COMPLEX"
        elif "OUT_OF_SCOPE" in raw or "OUT OF SCOPE" in raw:
            query_type = "OUT_OF_SCOPE"
        else:
            print(f"[BundleIQ] Unexpected classifier output: {repr(raw)} — defaulting to PLANS")
            query_type = "PLANS"
    except Exception as e:
        print(f"[BundleIQ] Supervisor classification error: {e}")
        query_type = "PLANS"
    return {"query_type": query_type}


def call_plans_agent(state: BundleIQState) -> dict:
    """Supervisor node: delegate PLANS query to Plans Agent sub-graph."""
    print("[BundleIQ] Supervisor -> Plans Agent")
    result = _plans_agent.invoke({
        "customer_message":  state["customer_message"],
        "history":           state.get("history", []),
        "response":          "",
        "query_type":        state.get("query_type", "PLANS"),
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
    })
    return {
        "response":   result["response"],
        "history":    result.get("history", state.get("history", [])),
        "specialist": "plans_agent",
    }


def call_promotions_agent(state: BundleIQState) -> dict:
    """Supervisor node: delegate PROMOTIONS query to Promotions Agent sub-graph."""
    print("[BundleIQ] Supervisor -> Promotions Agent")
    result = _promotions_agent.invoke({
        "customer_message":  state["customer_message"],
        "history":           state.get("history", []),
        "response":          "",
        "query_type":        state.get("query_type", "PROMOTIONS"),
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
    })
    return {
        "response":   result["response"],
        "history":    result.get("history", state.get("history", [])),
        "specialist": "promotions_agent",
    }


# ---------------------------------------------------------------------------
# TODO 5 of 5 — implement call_compliance_agent(state)
# ---------------------------------------------------------------------------
# Supervisor node: delegate to the Compliance Agent sub-graph.
# Called after every specialist (Plans Agent or Promotions Agent) response.
#
# Key rules:
#   1. Pass the CURRENT response from state — that's what compliance checks.
#   2. Reset compliance_status: "" so stale FAIL from a previous turn doesn't
#      carry forward.
#   3. Return the (possibly revised) response + compliance_status.
#      Do NOT update history here — the specialist already did that.
#
# Shape:
#   print("[BundleIQ] Supervisor -> Compliance Agent")
#   result = _compliance_agent.invoke({
#       "customer_message":  state["customer_message"],
#       "response":          state["response"],        ← pass the draft
#       "history":           state.get("history", []),
#       "query_type":        state.get("query_type", ""),
#       "retrieved_docs":    state.get("retrieved_docs", []),
#       "specialist":        state.get("specialist", ""),
#       "compliance_status": "",                       ← always reset
#   })
#   return {
#       "response":          result["response"],
#       "compliance_status": result.get("compliance_status", "PASS"),
#   }
# ---------------------------------------------------------------------------

def call_compliance_agent(state: BundleIQState) -> dict:
    """Supervisor node: run the Compliance Agent sub-graph on the specialist's draft."""
    # TODO 5: invoke _compliance_agent, return response + compliance_status
    raise NotImplementedError("TODO 5: implement call_compliance_agent()")


def escalate(state: BundleIQState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": ESCALATE_RESPONSE},
    ]
    return {"response": ESCALATE_RESPONSE, "history": new_history, "specialist": "escalated"}


def decline(state: BundleIQState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": DECLINE_RESPONSE},
    ]
    return {"response": DECLINE_RESPONSE, "history": new_history, "specialist": "declined"}


def route_supervisor(state: BundleIQState) -> str:
    qt = state.get("query_type", "PLANS")
    if qt == "PROMOTIONS":
        return "call_promotions_agent"
    if qt == "COMPLEX":
        return "escalate"
    if qt == "OUT_OF_SCOPE":
        return "decline"
    return "call_plans_agent"
