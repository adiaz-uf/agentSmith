"""Unit tests for the sandbox final_answer() built-in (Issue #26)."""

from __future__ import annotations

import pytest

from agent_smith.sandbox.runner import ProcessSandbox


def test_final_answer_captures_string_argument() -> None:
    """Calling final_answer() captures the answer and succeeds without terminating the worker."""
    solution = "def add(a, b):\n    return a + b\n"
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(f"final_answer({solution!r})")
        assert res.success is True
        assert res.final_answer == solution
        assert res.error is None
        assert res.terminated is False
        assert sandbox.is_alive is True


def test_code_after_final_answer_does_not_run() -> None:
    """Execution stops immediately at final_answer(); trailing code is skipped."""
    code = "print('before')\nx = 1\nfinal_answer('done')\nx = 999\nprint('after')\n"
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(code)
        assert res.success is True
        assert res.final_answer == "done"
        assert res.stdout == "before\n"

        # Variable assignment after final_answer() never happened.
        res2 = sandbox.execute("x")
        assert res2.success is True
        assert res2.return_value == "1"
        assert res2.final_answer is None


def test_final_answer_cannot_be_swallowed_by_except_exception() -> None:
    """try/except Exception around final_answer() must still terminate the snippet."""
    code = (
        "try:\n"
        "    final_answer('escaped_try')\n"
        "except Exception:\n"
        "    print('swallowed')\n"
        "print('should_not_run')\n"
    )
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(code)
        assert res.success is True
        assert res.final_answer == "escaped_try"
        assert res.stdout == ""


def test_final_answer_works_from_nested_function_and_loop() -> None:
    """Calling final_answer() inside nested control flow unwinds cleanly."""
    code = (
        "def solve():\n"
        "    for i in range(5):\n"
        "        if i == 2:\n"
        "            final_answer('found-2')\n"
        "    return 'never'\n"
        "solve()\n"
        "print('unreachable')\n"
    )
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(code)
        assert res.success is True
        assert res.final_answer == "found-2"
        assert res.stdout == ""


@pytest.mark.parametrize("expr", ["None", "''", "'   \\n\\t  '"])
def test_final_answer_rejects_empty_or_none(expr: str) -> None:
    """Empty strings and None produce actionable ValueError feedback instead of empty solutions."""
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(f"final_answer({expr})")
        assert res.success is False
        assert res.error_type == "ValueError"
        assert res.final_answer is None
        assert "non-empty" in (res.error or "").lower()


def test_final_answer_coerces_non_string_values_to_str() -> None:
    """Non-string answers are coerced to str."""
    with ProcessSandbox() as sandbox:
        res = sandbox.execute("final_answer(42)")
        assert res.success is True
        assert res.final_answer == "42"


def test_final_answer_persists_after_reset_and_without_mcp() -> None:
    """final_answer is always available as a sandbox built-in even after reset()."""
    with ProcessSandbox() as sandbox:
        res1 = sandbox.execute("final_answer('first')")
        assert res1.success is True
        assert res1.final_answer == "first"

        sandbox.reset()

        res2 = sandbox.execute("final_answer('second')")
        assert res2.success is True
        assert res2.final_answer == "second"


def test_final_answer_handles_multiline_patch() -> None:
    """SWE-bench style unified diff patches are preserved verbatim."""
    patch = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(f"patch = {patch!r}\nfinal_answer(patch)")
        assert res.success is True
        assert res.final_answer == patch
