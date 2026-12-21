"""
BundleIQ — Session 15: MCP Server over SSE (starter)

What changed from S14:
  - Transport: stdio (subprocess per-call) → SSE (persistent HTTP service)
  - The MCP server now runs as a standalone HTTP service on port 8001.

TODO 5: Change the entry point to use SSE transport.
  Replace the existing stdio/subprocess start with:
    mcp.settings.host = MCP_HOST
    mcp.settings.port = MCP_PORT
    mcp.run(transport="sse")
"""

import os
import sqlite3
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Server instantiation
# ---------------------------------------------------------------------------

mcp = FastMCP("bundleiq-tools")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"  # shared bundleiq/data/
DB_PATH  = DATA_DIR / "teleconnect_data.db"

MCP_HOST = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_PORT", "8001"))

# ---------------------------------------------------------------------------
# MCP Tools (identical to s14 — only the transport changes)
# ---------------------------------------------------------------------------

@mcp.tool()
def query_plans(plan_type: str = "all") -> str:
    """Fetch current TeleConnect plans from the database.

    Args:
        plan_type: Which plans to return. Options:
            "mobile"    -- all mobile/prepaid plans
            "broadband" -- all home broadband plans
            "bundle"    -- all device bundles
            "all"       -- all plan types (default)

    Returns formatted plan information as a plain-text string.
    """
    conn  = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    lines = []

    if plan_type in ("mobile", "all"):
        rows = conn.execute(
            "SELECT name, price, data_gb, validity_days, speed_mbps "
            "FROM mobile_plans ORDER BY price"
        ).fetchall()
        for name, price, data, validity, speed in rows:
            lines.append(
                f"{name}: ₹{price}/month, {data}GB data, {validity}-day validity, {speed}Mbps"
            )

    if plan_type in ("broadband", "all"):
        rows = conn.execute(
            "SELECT name, price, speed_mbps, data_limit_gb "
            "FROM broadband_plans ORDER BY price"
        ).fetchall()
        for name, price, speed, data in rows:
            limit = f"{data}GB" if data else "Unlimited"
            lines.append(f"Broadband {name}: ₹{price}/month, {speed}Mbps, {limit}")

    if plan_type in ("bundle", "all"):
        rows = conn.execute(
            "SELECT name, price, includes "
            "FROM bundles ORDER BY price"
        ).fetchall()
        for name, price, includes in rows:
            lines.append(f"Bundle {name}: ₹{price}/month — {includes}")

    conn.close()
    return "\n".join(lines) if lines else "No plan data found."


@mcp.tool()
def query_promotions(category: str = "all") -> str:
    """Fetch current TeleConnect promotional offers from the database.

    Args:
        category: Filter by category. Examples: "mobile", "broadband", "device".
                  Use "all" for all current promotions.

    Returns promotion names, discount details, and validity dates.
    """
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)

    if category.lower() == "all":
        rows = conn.execute(
            "SELECT name, description, discount_pct, valid_until "
            "FROM promotions ORDER BY valid_until"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT name, description, discount_pct, valid_until "
            "FROM promotions WHERE category LIKE ? ORDER BY valid_until",
            (f"%{category}%",),
        ).fetchall()

    conn.close()

    if not rows:
        return f"No TeleConnect promotions found for category: '{category}'."

    parts = []
    for name, desc, discount, valid_until in rows:
        parts.append(
            f"{name}\n"
            f"  {desc}\n"
            f"  Discount: {discount}%  |  Valid until: {valid_until}"
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# TODO 5: Start the MCP server with SSE transport.
#
# Replace the placeholder below with:
#   print(f"[BundleIQ MCP] Starting SSE server on http://{MCP_HOST}:{MCP_PORT}/sse")
#   mcp.settings.host = MCP_HOST
#   mcp.settings.port = MCP_PORT
#   mcp.run(transport="sse")
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    raise NotImplementedError(
        "TODO 5: Start the MCP server with SSE transport. "
        "See the comment above for the required code."
    )
