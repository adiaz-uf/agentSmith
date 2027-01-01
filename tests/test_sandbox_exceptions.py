"""Unit tests for exception propagation and trimmed tracebacks (Issue #25)."""

from __future__ import annotations

import pytest

from agent_smith.core.models import SandboxConfig
from agent_smith.sandbox.runner import ProcessSandbox


def test_ordinary_exception_returns_observation_with_trimmed_traceback() -> None:
    """Ordinary exceptions are captured, keep the worker alive, and hide worker internals."""
    code = "def boom():\n    raise ValueError('bad input')\nboom()\n"
    with ProcessSandbox() as sandbox:
        res = sandbox.execute(code)
        assert res.success is False
        assert res.error_type == "ValueError"
        assert "ValueError: bad input" in (res.error or "")
        assert "<sandbox>" in (res.error or "")
        assert "worker.py" not in (res.error or "")
        assert sandbox.is_alive is True

        # Subsequent code still runs in the same worker.
        res2 = sandbox.execute("1 + 1")
        assert res2.success is True
        assert res2.return_value == "2"


def test_syntax_error_returns_clean_message_without_worker_frames() -> None:
    """Syntax errors are captured as observations without leaking sandbox internals."""
    with ProcessSandbox() as sandbox:
        res = sandbox.execute("def broken(:\n    pass\n")
        assert res.success is False
        assert res.error_type == "SyntaxError"
        assert "worker.py" not in (res.error or "")
        assert sandbox.is_alive is True


@pytest.mark.parametrize(
    ("code", "expected_code"),
    [
        ("raise SystemExit(42)", 42),
        ("raise SystemExit('bye')", "bye"),
        ("raise SystemExit()", None),
    ],
)
def test_system_exit_propagates_to_caller(code: str, expected_code: int | str | None) -> None:
    """raise SystemExit inside sandboxed code must propagate instead of being swallowed."""
    with ProcessSandbox() as sandbox:
        with pytest.raises(SystemExit) as exc_info:
            sandbox.execute(code)
        assert exc_info.value.code == expected_code
        assert sandbox.is_alive is False

        # Sandbox can still restart cleanly afterwards if reused.
        res = sandbox.execute("'restarted'")
        assert res.success is True
        assert res.return_value == "'restarted'"


def test_sys_exit_propagates_when_sys_authorized() -> None:
    """sys.exit() propagates SystemExit with the original exit code."""
    config = SandboxConfig(authorized_imports=["sys"])
    with ProcessSandbox(config=config) as sandbox:
        with pytest.raises(SystemExit) as exc_info:
            sandbox.execute("import sys\nsys.exit(7)")
        assert exc_info.value.code == 7
        assert sandbox.is_alive is False


def test_keyboard_interrupt_in_sandbox_propagates_to_caller() -> None:
    """raise KeyboardInterrupt inside sandboxed code must not be swallowed."""
    with ProcessSandbox() as sandbox:
        with pytest.raises(KeyboardInterrupt) as exc_info:
            sandbox.execute("raise KeyboardInterrupt('stop now')")
        assert "stop now" in str(exc_info.value)
        assert sandbox.is_alive is False


def test_host_keyboard_interrupt_kills_worker_and_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+C in the host while waiting on execution kills the worker and re-raises."""
    with ProcessSandbox() as sandbox:
        sandbox.start()
        assert sandbox.is_alive is True

        def fake_recv(timeout: float) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(sandbox, "_recv", fake_recv)

        with pytest.raises(KeyboardInterrupt):
            sandbox.execute("while True: pass")

        assert sandbox.is_alive is False
