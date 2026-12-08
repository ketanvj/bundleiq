"""
S11 test suite — Multi-Agent Architecture Part 2: Compliance Agent.

All tests use mocks. No LLM calls, no MCP server, no database.

Run from s11/solution/:
    python -m pytest ../tests/ -v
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
    BLOCKLIST,
    _check_compliance_logic,
    _extract_prices,
    check_trai,
    revise_response,
    route_compliance,
    create_compliance_agent,
    call_compliance_agent,
    create_plans_agent,
    create_promotions_agent,
    call_plans_agent,
    call_promotions_agent,
    classify,
    escalate,
    decline,
    route_supervisor,
)
from bundleiq.agent import build_graph
from bundleiq.state import BundleIQState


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
# Compliance helpers
# ===========================================================================

class TestExtractPrices:
    def test_extracts_rs_price(self):
        assert _extract_prices("The plan costs Rs. 599 per month.") == [599]

    def test_extracts_rupee_symbol(self):
        assert _extract_prices("Available at ₹999 only.") == [999]

    def test_extracts_multiple_prices(self):
        prices = _extract_prices("Plans from Rs. 299 to Rs. 1499 per month.")
        assert 299 in prices and 1499 in prices

    def test_ignores_percentages(self):
        assert _extract_prices("50% discount available.") == []

    def test_handles_comma_in_price(self):
        result = _extract_prices("Device costs Rs. 12,999.")
        assert 12999 in result

    def test_case_insensitive_rs(self):
        assert _extract_prices("RS. 599 per month") == [599]


class TestCheckComplianceLogic:
    def test_banned_phrase_guaranteed_coverage(self):
        ok, reason = _check_compliance_logic("TeleConnect has guaranteed coverage everywhere.")
        assert not ok
        assert "banned phrase" in reason

    def test_banned_phrase_no_dead_zones(self):
        ok, reason = _check_compliance_logic("Our network has no dead zones in India.")
        assert not ok
        assert "banned phrase" in reason

    def test_case_insensitive_banned_phrase(self):
        ok, reason = _check_compliance_logic("Guaranteed Coverage in all cities.")
        assert not ok

    def test_incorrect_price(self):
        with patch.object(_nodes, "_load_valid_prices", return_value={599, 999, 1499}):
            ok, reason = _check_compliance_logic("The plan is available at Rs. 9999 per month.")
        assert not ok
        assert "incorrect price" in reason

    def test_valid_price_passes(self):
        with patch.object(_nodes, "_load_valid_prices", return_value={599, 999, 1499}):
            ok, reason = _check_compliance_logic("The plan costs Rs. 599 per month.")
        assert ok
        assert reason == "PASS"

    def test_no_prices_passes(self):
        ok, reason = _check_compliance_logic("Please visit your nearest TeleConnect store.")
        assert ok
        assert reason == "PASS"

    def test_db_unreachable_fails_open(self):
        # If _load_valid_prices returns empty set, price check is skipped (fail open).
        with patch.object(_nodes, "_load_valid_prices", return_value=set()):
            ok, reason = _check_compliance_logic("The plan is available at Rs. 99999.")
        assert ok   # fail open — don't block when DB is unreachable


# ===========================================================================
# Compliance Agent nodes
# ===========================================================================

class TestCheckTrai:
    def test_sets_pass_on_clean_response(self):
        with patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            result = check_trai(_state(response="The plan costs Rs. 599 per month."))
        assert result["compliance_status"] == "PASS"

    def test_sets_fail_on_violation(self):
        with patch.object(_nodes, "_check_compliance_logic",
                          return_value=(False, "banned phrase: 'guaranteed coverage'")):
            result = check_trai(_state(response="We have guaranteed coverage."))
        assert result["compliance_status"].startswith("FAIL")
        assert "guaranteed coverage" in result["compliance_status"]


class TestReviseResponse:
    def test_calls_llm_and_returns_revised(self):
        with patch.object(_nodes, "llm") as mock_llm:
            mock_llm.invoke.return_value = MagicMock(
                content="Coverage is available in most areas. BundleIQ | TeleConnect India"
            )
            result = revise_response(_state(
                response="We have guaranteed coverage everywhere.",
                compliance_status="FAIL: banned phrase: 'guaranteed coverage'",
            ))
        assert result["compliance_status"] == "REVISED"
        assert "Coverage is available" in result["response"]

    def test_uses_safe_fallback_on_llm_error(self):
        with patch.object(_nodes, "llm") as mock_llm:
            mock_llm.invoke.side_effect = Exception("LLM error")
            result = revise_response(_state(
                response="No dead zones guaranteed.",
                compliance_status="FAIL: banned phrase: 'no dead zones'",
            ))
        assert result["compliance_status"] == "REVISED"
        assert len(result["response"]) > 0


# ===========================================================================
# Compliance Agent factory and routing
# ===========================================================================

class TestRouteCompliance:
    def test_routes_to_revise_on_fail(self):
        assert route_compliance(_state(compliance_status="FAIL: banned phrase")) == "revise"

    def test_routes_to_end_on_pass(self):
        from langgraph.graph import END
        assert route_compliance(_state(compliance_status="PASS")) == END

    def test_routes_to_end_on_revised(self):
        from langgraph.graph import END
        assert route_compliance(_state(compliance_status="REVISED")) == END

    def test_routes_to_end_on_empty(self):
        from langgraph.graph import END
        assert route_compliance(_state(compliance_status="")) == END


class TestCreateComplianceAgent:
    def test_returns_compiled_graph(self):
        agent = create_compliance_agent()
        assert agent is not None

    def test_two_independent_instances_differ(self):
        a = create_compliance_agent()
        b = create_compliance_agent()
        assert a is not b

    def test_agent_invocable_pass(self):
        agent = create_compliance_agent()
        with patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            result = agent.invoke(_state(response="Clean response."))
        assert result["compliance_status"] == "PASS"

    def test_agent_invocable_fail_and_revise(self):
        agent = create_compliance_agent()
        with patch.object(_nodes, "_check_compliance_logic",
                          return_value=(False, "banned phrase: 'guaranteed coverage'")), \
             patch.object(_nodes, "llm") as mock_llm:
            mock_llm.invoke.return_value = MagicMock(content="Revised. BundleIQ | TeleConnect India")
            result = agent.invoke(_state(
                response="Guaranteed coverage everywhere.",
                compliance_status="",
            ))
        assert result["compliance_status"] == "REVISED"


# ===========================================================================
# call_compliance_agent supervisor node
# ===========================================================================

class TestCallComplianceAgent:
    def test_pass_returns_original_response(self):
        with patch.object(_nodes, "_compliance_agent") as mock_agent:
            mock_agent.invoke.return_value = {
                "response": "Clean response.",
                "compliance_status": "PASS",
            }
            result = call_compliance_agent(_state(response="Clean response.", specialist="plans_agent"))
        assert result["response"] == "Clean response."
        assert result["compliance_status"] == "PASS"

    def test_revised_returns_new_response(self):
        with patch.object(_nodes, "_compliance_agent") as mock_agent:
            mock_agent.invoke.return_value = {
                "response": "Compliant rewrite.",
                "compliance_status": "REVISED",
            }
            result = call_compliance_agent(_state(
                response="Guaranteed coverage.",
                specialist="promotions_agent",
            ))
        assert result["response"] == "Compliant rewrite."
        assert result["compliance_status"] == "REVISED"

    def test_resets_compliance_status_before_invoke(self):
        """Stale FAIL from a previous turn must not carry forward."""
        captured = {}
        def fake_invoke(state_dict):
            captured["compliance_status"] = state_dict.get("compliance_status")
            return {"response": "ok", "compliance_status": "PASS"}

        with patch.object(_nodes, "_compliance_agent") as mock_agent:
            mock_agent.invoke.side_effect = fake_invoke
            call_compliance_agent(_state(
                response="ok",
                compliance_status="FAIL: stale",
            ))
        assert captured["compliance_status"] == ""


# ===========================================================================
# Classify and routing
# ===========================================================================

class TestClassify:
    def test_blocklist_returns_out_of_scope(self):
        for phrase in BLOCKLIST:
            result = classify(_state(customer_message=phrase))
            assert result["query_type"] == "OUT_OF_SCOPE", f"BLOCKLIST phrase not caught: {phrase!r}"

    def test_short_message_returns_out_of_scope(self):
        assert classify(_state(customer_message="hi"))["query_type"] == "OUT_OF_SCOPE"

    def test_plans_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="PLANS")
            assert classify(_state(customer_message="What are the 5G plans?"))["query_type"] == "PLANS"

    def test_promotions_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="PROMOTIONS")
            assert classify(_state(customer_message="Are there cashback offers?"))["query_type"] == "PROMOTIONS"

    def test_complex_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="COMPLEX")
            assert classify(_state(customer_message="Which plan is best for me?"))["query_type"] == "COMPLEX"

    def test_out_of_scope_classification(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="OUT_OF_SCOPE")
            assert classify(_state(customer_message="Who won the cricket World Cup?"))["query_type"] == "OUT_OF_SCOPE"

    def test_unexpected_output_defaults_to_plans(self):
        with patch.object(_nodes, "classifier_llm") as m:
            m.invoke.return_value = MagicMock(content="GIBBERISH")
            assert classify(_state(customer_message="something valid here"))["query_type"] == "PLANS"


class TestRouteSupervisor:
    def test_plans_routes_to_plans_agent(self):
        assert route_supervisor(_state(query_type="PLANS")) == "call_plans_agent"

    def test_promotions_routes_to_promotions_agent(self):
        assert route_supervisor(_state(query_type="PROMOTIONS")) == "call_promotions_agent"

    def test_complex_routes_to_escalate(self):
        assert route_supervisor(_state(query_type="COMPLEX")) == "escalate"

    def test_oos_routes_to_decline(self):
        assert route_supervisor(_state(query_type="OUT_OF_SCOPE")) == "decline"

    def test_unknown_defaults_to_plans(self):
        assert route_supervisor(_state(query_type="")) == "call_plans_agent"


# ===========================================================================
# Full graph — compliance wired in
# ===========================================================================

class TestFullGraph:
    def test_plans_query_passes_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_run_tool", return_value="5G Plan: Rs. 599"), \
             patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            mock_cls.invoke.return_value   = MagicMock(content="PLANS")
            mock_tools.invoke.return_value = MagicMock(
                content="The 5G plan costs Rs. 599.",
                tool_calls=[],
            )
            result = graph.invoke(_state(customer_message="What are the 5G plans?"))
        assert result["specialist"] == "plans_agent"
        assert result["compliance_status"] == "PASS"

    def test_plans_query_fails_compliance_and_revises(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_run_tool", return_value="Coverage: nationwide"), \
             patch.object(_nodes, "_check_compliance_logic",
                          return_value=(False, "banned phrase: 'guaranteed coverage'")), \
             patch.object(_nodes, "llm") as mock_llm:
            mock_cls.invoke.return_value   = MagicMock(content="PLANS")
            mock_tools.invoke.return_value = MagicMock(
                content="Guaranteed coverage in all areas.",
                tool_calls=[],
            )
            mock_llm.invoke.return_value = MagicMock(content="Coverage varies by location. BundleIQ | TeleConnect India")
            result = graph.invoke(_state(customer_message="What is the coverage like?"))
        assert result["compliance_status"] == "REVISED"
        assert "Coverage varies" in result["response"]

    def test_escalate_skips_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls:
            mock_cls.invoke.return_value = MagicMock(content="COMPLEX")
            result = graph.invoke(_state(customer_message="Which plan is best for me?"))
        assert result["specialist"] == "escalated"
        assert result["compliance_status"] == ""

    def test_decline_skips_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls:
            mock_cls.invoke.return_value = MagicMock(content="OUT_OF_SCOPE")
            result = graph.invoke(_state(customer_message="Who won the cricket World Cup?"))
        assert result["specialist"] == "declined"
        assert result["compliance_status"] == ""

    def test_promotions_query_passes_compliance(self):
        graph = build_graph()
        with patch.object(_nodes, "classifier_llm") as mock_cls, \
             patch.object(_nodes, "llm_with_tools") as mock_tools, \
             patch.object(_nodes, "_check_compliance_logic", return_value=(True, "PASS")):
            mock_cls.invoke.return_value   = MagicMock(content="PROMOTIONS")
            mock_tools.invoke.return_value = MagicMock(
                content="10% cashback offer valid until Dec 2026.",
                tool_calls=[],
            )
            result = graph.invoke(_state(customer_message="Are there any cashback offers?"))
        assert result["specialist"] == "promotions_agent"
        assert result["compliance_status"] == "PASS"


# ===========================================================================
# build_graph
# ===========================================================================

class TestBuildGraph:
    def test_no_checkpointer_by_default(self):
        graph = build_graph()
        assert graph is not None

    def test_accepts_memory_checkpointer(self):
        from langgraph.checkpoint.memory import MemorySaver
        graph = build_graph(checkpointer=MemorySaver())
        assert graph is not None
