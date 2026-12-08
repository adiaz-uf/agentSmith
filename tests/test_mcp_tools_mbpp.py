"""Tests for mcp_tools_mbpp.py (issue #45): direct calls and through the MCP client."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from agent_smith.mcp_client import MCPClient

ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = ROOT / "mcp_tools_mbpp.py"

# mcp_tools_mbpp.py lives at the repo root (not a package): load it by path.
_spec = importlib.util.spec_from_file_location("mcp_tools_mbpp", SERVER_PATH)
mbpp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mbpp)

GOOD = "def add(a, b):\n    return a + b\n"
TESTS = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]


def call(code: str, test_list=TESTS, test_imports=None) -> dict:
    return json.loads(mbpp.run_tests(code, test_list, test_imports))


# --- Step 1: _lhs_value ------------------------------------------------------


def test_lhs_value_eq():
    assert mbpp._lhs_value("assert add(1, 2) == 4", {"add": lambda a, b: a + b}) == "3"


def test_lhs_value_repr_of_strings():
    ns = {"f": lambda: "helo"}
    assert mbpp._lhs_value('assert f() == "heo"', ns) == "'helo'"


def test_lhs_value_not_eq_returns_none():
    assert mbpp._lhs_value("assert x > 0", {"x": -1}) is None


def test_lhs_value_bad_syntax_returns_none():
    assert mbpp._lhs_value("assert (", {}) is None


def test_lhs_value_eval_error_returns_none():
    assert mbpp._lhs_value("assert boom() == 1", {}) is None


def test_lhs_value_truncates_long_repr():
    ns = {"f": lambda: "x" * 10_000}
    assert len(mbpp._lhs_value("assert f() == ''", ns)) <= mbpp.MAX_REPR_CHARS


# --- run_tests, direct call --------------------------------------------------


def test_correct_solution():
    r = call(GOOD)
    assert r["success"] is True
    assert r["passed"] == 2
    assert r["total"] == 2
    assert isinstance(r["output"], str)


def test_wrong_solution_shows_failing_assert_and_got():
    r = call("def add(a, b):\n    return a - b\n")
    assert r["success"] is False
    assert r["passed"] == 1  # add(0, 0) == 0 still passes
    assert "add(1, 2) == 3" in r["output"]
    assert "got -1" in r["output"]


def test_syntax_error():
    r = call("def add(a, b) return a + b")
    assert r["success"] is False
    assert r["passed"] == 0
    assert "SyntaxError" in r["output"]


def test_runtime_exception():
    r = call("def add(a, b):\n    return a / 0\n")
    assert r["success"] is False
    assert "ZeroDivisionError" in r["output"]


def test_exception_at_definition_time():
    r = call("raise RuntimeError('boom')\n")
    assert r["success"] is False
    assert "RuntimeError" in r["output"]


def test_infinite_loop_times_out(monkeypatch):
    monkeypatch.setattr(mbpp, "DEFAULT_TIMEOUT_S", 1)
    r = call("def add(a, b):\n    while True:\n        pass\n")
    assert r["success"] is False
    assert "Timed out" in r["output"]


def test_hard_crash_is_reported():
    # os._exit kills the child without printing the results JSON.
    r = call("import os\nos._exit(3)\n")
    assert r["success"] is False
    assert r["output"]  # some message, server did not crash


def test_server_survives_after_failures(monkeypatch):
    monkeypatch.setattr(mbpp, "DEFAULT_TIMEOUT_S", 1)
    call("def add(a, b):\n    while True:\n        pass\n")
    assert call(GOOD)["success"] is True


def test_test_imports_are_applied():
    r = call(GOOD, ["assert add(1, 2) == math.floor(3.5)"], ["import math"])
    assert r["success"] is True


def test_candidate_prints_do_not_break_parsing():
    r = call("def add(a, b):\n    print('noise')\n    return a + b\n")
    assert r["success"] is True


def test_main_guard_in_candidate_code():
    r = call(GOOD + "\nif __name__ == '__main__':\n    print(add(1, 2))\n")
    assert r["success"] is True


def test_candidate_cannot_forge_results():
    fake = json.dumps({"stage": "tests", "results": [{"passed": True}, {"passed": True}]})
    r = call(f"def add(a, b):\n    print({fake!r})\n    return 0\n")
    assert r["success"] is False


def test_output_is_truncated():
    many = [f"assert add({i}, 0) == -1" for i in range(500)]
    r = call(GOOD, many)
    assert r["success"] is False
    assert len(r["output"]) <= mbpp.MAX_OUTPUT_CHARS + 50  # room for a "truncated" marker


# --- Through the real MCP client over stdio ----------------------------------


def test_run_tests_over_mcp_stdio():
    with MCPClient.from_stdio([sys.executable, str(SERVER_PATH)]) as client:
        assert "run_tests" in [t.name for t in client.list_tools()]
        ok = client.call_tool("run_tests", {"code": GOOD, "test_list": TESTS})
        assert json.loads(ok.content[0].text)["success"] is True
        bad = client.call_tool(
            "run_tests", {"code": "def add(a, b):\n    return 0\n", "test_list": TESTS}
        )
        assert json.loads(bad.content[0].text)["success"] is False
