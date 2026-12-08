"""
S12 test suite — Streamlit UI + Token Streaming + Human-in-the-Loop.

Tests cover:
  1. Streaming callback slot exists and defaults to None
  2. Streaming callback is called when set
  3. Compliance agent (unchanged from S11) passes/fails/revises
  4. Full graph compilation and routing
  5. Pure helper functions from app.py

No LLM calls, no MCP server, no database.

Run from s12/solution/:
    python -m pytest ../tests/test_s12.py -v
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Path setup — point at the solution package
# ---------------------------------------------------------------------------
SOLUTION_DIR = Path(__file__).parent.parent / "solution"
sys.path.insert(0, str(SOLUTION_DIR))

import bundleiq.nodes as _nodes
from bundleiq.nodes import (
    _stream_callback,
    _agent_respond,
    _plans_respond,
    _promotions_respond,
    _check_compliance_logic,
    check_trai,
    revise_response,
    route_compliance,
    create_compliance_agent,
    call_compliance_agent,
    classify,
    escalate,
    decline,
    route_supervisor,
)
from bundleiq.agent import build_graph


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(**kwargs) -> dict:
    base = {
        "customer_message":  "test",
        "response":          "",
        "history":           [],
        "query_type":        "",
        "retrieved_docs":    [],
        "specialist":        "",
        "compliance_status": "",
    }
    base.update(kwargs)
    return base


# ===========================================================================
# Streaming callback slot
# ===========================================================================

class TestStreamCallbackSlot:
    def test_slot_exists(self):
        assert hasattr(_nodes, "_stream_callback")

    def test_slot_defaults_to_none(self):
        # Save and restore to avoid affecting other tests
        original = _nodes._stream_callback
        try:
            assert _nodes._stream_callback is None
        finally:
            _nodes._stream_callback = original

    def test_slot_accepts_callable(self):
        original = _nodes._stream_callback
        try:
            _nodes._stream_callback = lambda t: None
            assert callable(_nodes._stream_callback)
        finally:
            _nodes._stream_callback = original


class TestStreamingBehavior:
    def test_streaming_calls_callback_per_token(self):
        """When _stream_callback is set, each token must reach the callback."""
        tokens = []
        with patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "llm") as mock_llm, \
             patch.object(_nodes, "_run_tool", return_value="5G Plan: Rs. 599"):
            # Simulate tool call in first response
            mock_tools.invoke.return_value = MagicMock(
                content="",
                tool_calls=[{"name": "query_plans", "args": {}, "id": "tc1"}],
            )
            # Simulate streaming response
            chunk1 = MagicMock(); chunk1.content = "The "
            chunk2 = MagicMock(); chunk2.content = "5G plan "
            chunk3 = MagicMock(); chunk3.content = "is Rs. 599."
            mock_llm.stream.return_value = iter([chunk1, chunk2, chunk3])

            original = _nodes._stream_callback
            try:
                _nodes._stream_callback = lambda t: tokens.append(t)
                _agent_respond(
                    _state(customer_message="What are the 5G plans?"),
                    "system prompt",
                    "Plans Agent",
                )
            finally:
                _nodes._stream_callback = original

        assert len(tokens) == 3
        assert "".join(tokens) == "The 5G plan is Rs. 599."

    def test_no_callback_uses_invoke(self):
        """Without a callback, llm.invoke() is used instead of llm.stream()."""
        with patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "llm") as mock_llm, \
             patch.object(_nodes, "_run_tool", return_value="5G Plan: Rs. 599"):
            mock_tools.invoke.return_value = MagicMock(
                content="",
                tool_calls=[{"name": "query_plans", "args": {}, "id": "tc1"}],
            )
            mock_llm.invoke.return_value = MagicMock(content="The 5G plan is Rs. 599.")

            original = _nodes._stream_callback
            try:
                _nodes._stream_callback = None
                result = _agent_respond(
                    _state(customer_message="What are the 5G plans?"),
                    "system prompt",
                    "Plans Agent",
                )
            finally:
                _nodes._stream_callback = original

        mock_llm.stream.assert_not_called()
        assert result["response"] == "The 5G plan is Rs. 599."

    def test_no_tool_calls_skips_streaming(self):
        """When LLM answers directly (no tool calls), result.content is used as-is."""
        with patch.object(_nodes, "llm_with_tools") as mock_tools:
            mock_tools.invoke.return_value = MagicMock(
                content="I can only help with TeleConnect services.",
                tool_calls=[],
            )
            original = _nodes._stream_callback
            try:
                _nodes._stream_callback = lambda t: None
                result = _agent_respond(
                    _state(customer_message="Write me a poem"),
                    "system prompt",
                    "Plans Agent",
                )
            finally:
                _nodes._stream_callback = original

        assert result["response"] == "I can only help with TeleConnect services."


# ===========================================================================
# Compliance (carry-over from S11 — just verify it still works)
# ===========================================================================

class TestComplianceIntegration:
    def test_pass_response_unchanged(self):
        with patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            result = check_trai(_state(response="The 5G plan costs Rs. 599 per month."))
        assert result["compliance_status"] == "PASS"

    def test_banned_phrase_flagged(self):
        ok, reason = _check_compliance_logic("TeleConnect has guaranteed coverage everywhere.")
        assert not ok and "banned phrase" in reason

    def test_full_graph_compliance_pass(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            mock_cls.invoke.return_value   = MagicMock(content="PLANS")
            mock_tools.invoke.return_value = MagicMock(
                content="The plan costs Rs. 599.",
                tool_calls=[],
            )
            result = graph.invoke(_state(customer_message="What are the plans?"))
        assert result["compliance_status"] == "PASS"


# ===========================================================================
# App helper functions (pure functions from app.py)
# ===========================================================================

class TestAppHelpers:
    def test_build_input_state_includes_all_keys(self):
        # Import from solution app.py
        sys.path.insert(0, str(SOLUTION_DIR))
        from app import build_input_state
        state = build_input_state("What plans are available?")
        assert state["customer_message"] == "What plans are available?"
        assert state["response"] == ""
        assert state["compliance_status"] == ""
        assert "retrieved_docs" in state

    def test_compliance_badge_pass(self):
        from app import compliance_badge
        assert "Compliant" in compliance_badge("PASS")

    def test_compliance_badge_revised(self):
        from app import compliance_badge
        assert "Revised" in compliance_badge("REVISED")

    def test_compliance_badge_fail(self):
        from app import compliance_badge
        assert "Violation" in compliance_badge("FAIL: banned phrase")

    def test_needs_human_review_true_on_revised(self):
        from app import needs_human_review
        assert needs_human_review({"compliance_status": "REVISED"}) is True

    def test_needs_human_review_false_on_pass(self):
        from app import needs_human_review
        assert needs_human_review({"compliance_status": "PASS"}) is False

    def test_format_route_label_includes_specialist(self):
        from app import format_route_label
        label = format_route_label({"specialist": "plans_agent", "compliance_status": "PASS", "query_type": "PLANS"})
        assert "plans_agent" in label


# ===========================================================================
# Full graph compilation
# ===========================================================================

class TestBuildGraph:
    def test_no_checkpointer(self):
        assert build_graph() is not None

    def test_with_memory_checkpointer(self):
        from langgraph.checkpoint.memory import MemorySaver
        assert build_graph(checkpointer=MemorySaver()) is not None
