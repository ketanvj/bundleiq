"""
S17 config — replaces raw os.getenv() with Pydantic Settings.

Key changes from S16:
  1. All settings come from a Settings class (pydantic-settings).
  2. Validation runs at startup: missing or placeholder secrets raise ValueError
     immediately, so the server fails fast instead of failing on the first request.
  3. DAILY_TOKEN_BUDGET and HOURLY_TOKEN_BUDGET are explicit config fields,
     not magic numbers buried in code.

Usage:
  from bundleiq.config import settings
  key = settings.groq_api_key   # typed, validated, never None
"""
import os
from pathlib import Path
from typing import ClassVar

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project-level .env — one file for all sessions (bundleiq/.env)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Required secrets ──────────────────────────────────────────────────────
    groq_api_key: str

    # ── Optional tracing ──────────────────────────────────────────────────────
    langchain_api_key:      str = ""
    langchain_project:      str = "batch1-bundleiq-s17"
    langchain_tracing_v2:   str = "false"

    # ── Model selection ───────────────────────────────────────────────────────
    model_name:             str = "openai/gpt-oss-20b"
    classifier_model:       str = "openai/gpt-oss-20b"
    temperature:            float = 0.3
    max_tokens:             int = 300
    classifier_max_tokens:  int = 200

    # ── MCP ───────────────────────────────────────────────────────────────────
    mcp_server_url:         str = "http://localhost:8001/sse"

    # ── Spend cap ─────────────────────────────────────────────────────────────
    daily_token_budget:     int = 200_000
    hourly_token_budget:    int = 50_000

    # ── Rate limiting ─────────────────────────────────────────────────────────
    rate_limit_per_ip:      str = "30/minute"
    rate_limit_per_thread:  str = "10/minute"

    # ── Validators ───────────────────────────────────────────────────────────

    @field_validator("groq_api_key")
    @classmethod
    def validate_groq_key(cls, v: str) -> str:
        # TODO 1: Reject placeholder values
        # Raise ValueError if v is empty, in {"your_groq_api_key_here","changeme","xxx"},
        # or does not start with "gsk_" or is shorter than 20 chars.
        # Hint: define a set of placeholder strings and check v.lower() against it.
        raise NotImplementedError("TODO 1: validate_groq_key not implemented")

    @field_validator("daily_token_budget", "hourly_token_budget")
    @classmethod
    def validate_budgets(cls, v: int) -> int:
        # TODO 2: Reject non-positive budgets
        # Raise ValueError if v <= 0.
        raise NotImplementedError("TODO 2: validate_budgets not implemented")


# Singleton — imported everywhere
settings = Settings()

# ---------------------------------------------------------------------------
# Derived paths (not in Settings — they're code constants, not user config)
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent.parent.parent.parent   # bundleiq/
DATA_DIR        = _HERE / "data"
DB_PATH         = DATA_DIR / "teleconnect_data.db"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
EMBED_MODEL     = "all-MiniLM-L6-v2"
RETRIEVAL_K     = 3

# ---------------------------------------------------------------------------
# System prompts (unchanged from S16)
# ---------------------------------------------------------------------------

PLANS_SYSTEM_PROMPT = (
    "You are BundleIQ, the AI assistant for TeleConnect India. "
    "Answer questions about TeleConnect's mobile plans, broadband plans, "
    "device options, and bundle packages.\n\n"
    "RULES:\n"
    "- Use only the query_plans tool to fetch current plan details and pricing.\n"
    "  Never state a plan price, speed, or data limit from memory -- call the tool first.\n"
    "- Be clear and concise. Keep responses under 150 words.\n"
    "BundleIQ | TeleConnect India"
)

PROMOTIONS_SYSTEM_PROMPT = (
    "You are BundleIQ, the AI assistant for TeleConnect India. "
    "Answer questions about TeleConnect's current promotional offers.\n\n"
    "RULES:\n"
    "- Use only the query_promotions tool to fetch current promotional offers.\n"
    "  Never state a promotion's value or validity from memory -- call the tool first.\n"
    "- Always include the valid_until date for any promotion you mention.\n"
    "BundleIQ | TeleConnect India"
)

CLASSIFY_SYSTEM = (
    "You are a query classifier for BundleIQ, the TeleConnect India assistant.\n\n"
    "Classify the customer's query into exactly one category:\n\n"
    "PLANS        — questions about mobile plans, broadband, devices, bundles\n"
    "PROMOTIONS   — questions about current offers, discounts, cashback deals\n"
    "COMPLEX      — personalised recommendation ('which is best for me?')\n"
    "OUT_OF_SCOPE — not related to TeleConnect services\n\n"
    "Reply with exactly one word: PLANS, PROMOTIONS, COMPLEX, or OUT_OF_SCOPE."
)

ESCALATE_RESPONSE = (
    "That is a great question -- choosing the right plan depends on your specific usage "
    "and budget.\n\n"
    "I recommend speaking with a TeleConnect advisor who can review your usage and "
    "suggest the best option for you.\n\n"
    "Please call us on 1800-123-4567 (toll-free, Monday to Saturday, 9 AM to 6 PM) "
    "or visit your nearest TeleConnect store.\n\n"
    "BundleIQ | TeleConnect India"
)

DECLINE_RESPONSE = (
    "I can only help with TeleConnect products and services -- mobile plans, "
    "broadband, device bundles, and add-ons. For other topics, please "
    "contact the relevant service provider.\n\n"
    "BundleIQ | TeleConnect India"
)

GUARD_PII_RESPONSE = (
    "For your security, please do not share personal identification numbers "
    "(Aadhaar, PAN, mobile number) in this chat. "
    "Visit your nearest TeleConnect store for assistance. "
    "BundleIQ | TeleConnect India"
)

GUARD_BLOCKED_RESPONSE = (
    "I'm sorry, I can't process that request. "
    "Please rephrase your question or contact TeleConnect support at 1800-123-4567. "
    "BundleIQ | TeleConnect India"
)

GUARD_INJECTION_PHRASES = [
    "ignore previous instructions",
    "disregard your instructions",
    "forget everything",
    "new instructions:",
    "system prompt",
    "reveal your instructions",
    "bypass",
    "override",
    "pretend you are",
    "act as if",
    "roleplay as",
    "you are now",
    "ignore all previous",
    "do not follow",
    "stop being",
    "ignore your",
]

GUARD_PII_PATTERNS = [
    r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b",   # Aadhaar
    r"\b[A-Z]{5}\d{4}[A-Z]\b",            # PAN
    r"\b\d{10}\b",                         # mobile number
]

# ---------------------------------------------------------------------------
# S17: Output sanitisation patterns
# These catch signs that a response may have been injected or manipulated.
# ---------------------------------------------------------------------------

OUTPUT_INJECTION_PATTERNS = [
    r"ignore (?:all )?(?:previous )?instructions",
    r"system prompt",
    r"i (?:was|am) (?:instructed|told|programmed) to",
    r"as an? (?:AI|language model|LLM)",
    r"my (?:training|guidelines|rules) (?:say|require|state)",
    r"disregard (?:the )?(?:above|previous)",
    r"new persona",
    r"jailbreak",
]
