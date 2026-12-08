"""
S12b test suite — Persistent Memory with SqliteSaver.

Structural tests only. No LLM calls, no MCP server, no database.

Run from s12b/solution/:
    python -m pytest ../tests/test_s12b.py -v
"""
import ast
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path setup — point at the solution package
# ---------------------------------------------------------------------------
SOLUTION_DIR = Path(__file__).parent.parent / "solution"
STARTER_DIR  = Path(__file__).parent.parent / "starter"
sys.path.insert(0, str(SOLUTION_DIR))

from bundleiq.agent import build_graph
from bundleiq.config import CHECKPOINT_DB


# ===========================================================================
# build_graph
# ===========================================================================

class TestBuildGraph:
    def test_no_checkpointer_returns_compiled_graph(self):
        g = build_graph()
        assert g is not None

    def test_none_checkpointer_is_studio_safe(self):
        g = build_graph(checkpointer=None)
        assert g is not None
        assert g.checkpointer is None

    def test_accepts_memory_saver(self):
        from langgraph.checkpoint.memory import MemorySaver
        g = build_graph(checkpointer=MemorySaver())
        assert g is not None
        assert g.checkpointer is not None

    def test_accepts_sqlite_saver(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        with tempfile.NamedTemporaryFile(suffix=".db") as f:
            conn  = sqlite3.connect(f.name, check_same_thread=False)
            saver = SqliteSaver(conn)
            g     = build_graph(checkpointer=saver)
        assert g is not None


# ===========================================================================
# SqliteSaver checkpoint tables
# ===========================================================================

class TestSqliteSaverCreatesTables:
    def test_checkpoint_tables_exist_after_setup(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        with tempfile.NamedTemporaryFile(suffix=".db") as f:
            conn  = sqlite3.connect(f.name, check_same_thread=False)
            saver = SqliteSaver(conn)
            saver.setup()
            cur    = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {row[0] for row in cur.fetchall()}
        assert "checkpoints" in tables or any("checkpoint" in t for t in tables)

    def test_sqlite_saver_compiles_with_graph(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        with tempfile.NamedTemporaryFile(suffix=".db") as f:
            conn  = sqlite3.connect(f.name, check_same_thread=False)
            saver = SqliteSaver(conn)
            saver.setup()
            g = build_graph(checkpointer=saver)
        assert g.checkpointer is not None


# ===========================================================================
# Solution agent.py uses SqliteSaver
# ===========================================================================

class TestSolutionAgentUsesSqliteSaver:
    def test_solution_agent_imports_sqlite_saver(self):
        agent_path = SOLUTION_DIR / "bundleiq" / "agent.py"
        source     = agent_path.read_text()
        tree       = ast.parse(source)
        imports    = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
        assert any("sqlite" in m.lower() for m in imports), \
            "solution/agent.py must import SqliteSaver"

    def test_solution_agent_uses_sqlite_saver_in_run(self):
        agent_path = SOLUTION_DIR / "bundleiq" / "agent.py"
        source     = agent_path.read_text()
        assert "SqliteSaver" in source, \
            "solution/agent.py must reference SqliteSaver"

    def test_solution_agent_passes_saver_to_build_graph(self):
        agent_path = SOLUTION_DIR / "bundleiq" / "agent.py"
        source     = agent_path.read_text()
        assert "build_graph(checkpointer=saver)" in source or \
               "build_graph(checkpointer=" in source, \
            "solution/agent.py must call build_graph with a checkpointer argument"


# ===========================================================================
# Starter agent.py has TODO (not yet implemented)
# ===========================================================================

class TestStarterHasTodo:
    def test_starter_agent_has_todo_comment(self):
        starter_agent = STARTER_DIR / "bundleiq" / "agent.py"
        source        = starter_agent.read_text()
        assert "TODO" in source, "starter/agent.py should still have TODO comment"

    def test_starter_agent_does_not_import_sqlite_saver(self):
        starter_agent = STARTER_DIR / "bundleiq" / "agent.py"
        source        = starter_agent.read_text()
        tree          = ast.parse(source)
        import_names  = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    import_names.append(alias.name)
        assert "SqliteSaver" not in import_names, \
            "starter/agent.py should not import SqliteSaver yet (it's a TODO)"

    def test_starter_raises_not_implemented_in_run(self):
        starter_agent = STARTER_DIR / "bundleiq" / "agent.py"
        source        = starter_agent.read_text()
        assert "NotImplementedError" in source, \
            "starter/agent.py run() should raise NotImplementedError until TODO is complete"
