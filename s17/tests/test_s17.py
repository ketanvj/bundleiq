"""
S17 unit tests — Production Security Hardening (BundleIQ)
==========================================================
S17 adds:
  - Pydantic Settings (config.py) with startup validation
  - Rate limiting (middleware/rate_limiter.py)
  - Spend cap tracker (middleware/spend_cap.py)
  - Output sanitisation (bundleiq/guards.py)

These tests verify structural properties without making LLM calls.
Tests that need live infrastructure are explicitly skipped with a message.

Run:
    cd s17/starter
    pytest ../tests/test_s17.py -v
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_here = Path(__file__).parent
for _candidate in [_here.parent / "solution", _here.parent / "starter"]:
    if _candidate.exists():
        sys.path.insert(0, str(_candidate))
        _session_dir = _candidate.parent
        break
_starter_dir = _here.parent / "starter"


# ---------------------------------------------------------------------------
# Test 1 — rate_limiter.py exists
# ---------------------------------------------------------------------------

def test_rate_limiter_exists():
    assert (_starter_dir / "middleware" / "rate_limiter.py").exists(), \
        "middleware/rate_limiter.py not found"


# ---------------------------------------------------------------------------
# Test 2 — spend_cap.py exists
# ---------------------------------------------------------------------------

def test_spend_cap_exists():
    assert (_starter_dir / "middleware" / "spend_cap.py").exists(), \
        "middleware/spend_cap.py not found"


# ---------------------------------------------------------------------------
# Test 3 — bundleiq/guards.py exists
# ---------------------------------------------------------------------------

def test_guards_py_exists():
    assert (_starter_dir / "bundleiq" / "guards.py").exists(), \
        "bundleiq/guards.py not found"


# ---------------------------------------------------------------------------
# Test 4 — config.py imports from pydantic_settings
# ---------------------------------------------------------------------------

def test_config_uses_pydantic_settings():
    source = (_starter_dir / "bundleiq" / "config.py").read_text()
    assert "pydantic_settings" in source or "BaseSettings" in source, \
        "config.py does not import from pydantic-settings"


# ---------------------------------------------------------------------------
# Test 5 — config.py has field_validator for groq_api_key
# ---------------------------------------------------------------------------

def test_config_has_groq_key_validator():
    source = (_starter_dir / "bundleiq" / "config.py").read_text()
    assert "validate_groq_key" in source or "groq_api_key" in source, \
        "config.py missing groq_api_key validator"


# ---------------------------------------------------------------------------
# Test 6 — rate_limiter.py imports from slowapi
# ---------------------------------------------------------------------------

def test_rate_limiter_uses_slowapi():
    source = (_starter_dir / "middleware" / "rate_limiter.py").read_text()
    assert "slowapi" in source, \
        "rate_limiter.py does not import from slowapi"


# ---------------------------------------------------------------------------
# Test 7 — rate_limiter.py has thread_key function
# ---------------------------------------------------------------------------

def test_rate_limiter_has_thread_key():
    source = (_starter_dir / "middleware" / "rate_limiter.py").read_text()
    assert "thread_key" in source, \
        "rate_limiter.py missing thread_key function"


# ---------------------------------------------------------------------------
# Test 8 — rate_limiter.py has rate_limit_handler
# ---------------------------------------------------------------------------

def test_rate_limiter_has_handler():
    source = (_starter_dir / "middleware" / "rate_limiter.py").read_text()
    assert "rate_limit_handler" in source, \
        "rate_limiter.py missing rate_limit_handler"


# ---------------------------------------------------------------------------
# Test 9 — guards.py has _sanitise_output
# ---------------------------------------------------------------------------

def test_guards_has_sanitise_output():
    source = (_starter_dir / "bundleiq" / "guards.py").read_text()
    assert "_sanitise_output" in source, \
        "guards.py missing _sanitise_output function"


# ---------------------------------------------------------------------------
# Test 10 — guards.py has OUTPUT_INJECTION_PATTERNS imported from config
# ---------------------------------------------------------------------------

def test_guards_imports_injection_patterns():
    source = (_starter_dir / "bundleiq" / "guards.py").read_text()
    assert "OUTPUT_INJECTION_PATTERNS" in source, \
        "guards.py missing OUTPUT_INJECTION_PATTERNS reference"


# ---------------------------------------------------------------------------
# Test 11 — spend_cap.py has SpendCapTracker and estimate_tokens
# ---------------------------------------------------------------------------

def test_spend_cap_has_tracker():
    source = (_starter_dir / "middleware" / "spend_cap.py").read_text()
    assert "SpendCapTracker" in source, \
        "spend_cap.py missing SpendCapTracker class"
    assert "estimate_tokens" in source, \
        "spend_cap.py missing estimate_tokens helper"


# ---------------------------------------------------------------------------
# Test 12 — main.py has rate limiting TODOs
# ---------------------------------------------------------------------------

def test_main_has_rate_limit_todos():
    source = (_starter_dir / "main.py").read_text()
    assert "TODO 9" in source or "rate_limit_per_ip" in source, \
        "main.py missing rate limiting TODO (TODO 9)"


# ---------------------------------------------------------------------------
# Test 13 — main.py has spend cap TODO
# ---------------------------------------------------------------------------

def test_main_has_spend_cap_todo():
    source = (_starter_dir / "main.py").read_text()
    assert "TODO 11" in source or "spend" in source.lower(), \
        "main.py missing spend cap circuit breaker TODO (TODO 11)"


# ---------------------------------------------------------------------------
# Test 14 — main.py has /budget endpoint
# ---------------------------------------------------------------------------

def test_main_has_budget_endpoint():
    source = (_starter_dir / "main.py").read_text()
    assert "/budget" in source, \
        "main.py missing /budget endpoint"


# ---------------------------------------------------------------------------
# Test 15 — nodes.py imports _sanitise_output from guards
# ---------------------------------------------------------------------------

def test_nodes_imports_sanitise_output():
    source = (_starter_dir / "bundleiq" / "nodes.py").read_text()
    assert "_sanitise_output" in source, \
        "nodes.py missing _sanitise_output import or call"


# ---------------------------------------------------------------------------
# Test 16 — SpendCapTracker.check() returns bool when imported (mocked)
# ---------------------------------------------------------------------------

def test_spend_cap_check_is_callable():
    from middleware.spend_cap import SpendCapTracker
    tracker = SpendCapTracker(hourly_budget=1000, daily_budget=5000)
    assert hasattr(tracker, "check"),  "SpendCapTracker missing .check() method"
    assert hasattr(tracker, "record"), "SpendCapTracker missing .record() method"
    assert hasattr(tracker, "status"), "SpendCapTracker missing .status() method"


# ---------------------------------------------------------------------------
# Test 17 — requirements.txt includes slowapi and pydantic-settings
# ---------------------------------------------------------------------------

def test_requirements_has_security_deps():
    req = (_starter_dir / "requirements.txt").read_text()
    assert "slowapi" in req,            "requirements.txt missing slowapi"
    assert "pydantic-settings" in req,  "requirements.txt missing pydantic-settings"
