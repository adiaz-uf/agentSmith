"""Subprocess worker loop for executing sandboxed Python code."""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import sys
import time
import traceback
from typing import Any, BinaryIO

from agent_smith.core.models import DEFAULT_AUTHORIZED_IMPORTS
from agent_smith.sandbox.imports import create_safe_import
from agent_smith.sandbox.protocol import (
    ExecutionResult,
    decode_ipc_message,
    encode_ipc_message,
)

# Builtins entries that give access to the import machinery, raw I/O,
# dynamic code execution, or namespace inspection.
_STRIPPED_BUILTINS = frozenset(
    {
        "__loader__",
        "__spec__",
        "open",
        "exec",
        "eval",
        "compile",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
        "memoryview",
        "help",
        "exit",
        "quit",
        "license",
        "credits",
        "copyright",
    }
)

# Attributes that allow escaping the sandbox via function globals, class
# hierarchies, or interpreter frames.
_BLOCKED_ATTRIBUTES = frozenset(
    {
        "__builtins__",
        "__loader__",
        "__spec__",
        "__import__",
        "__globals__",
        "__closure__",
        "__code__",
        "__func__",
        "__self__",
        "__wrapped__",
        "__dict__",
        "__class__",
        "__base__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__reduce__",
        "__reduce_ex__",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_back",
        "f_code",
        "tb_frame",
    }
)

_MISSING = object()


def _validate_ast(tree: ast.AST) -> None:
    """Reject AST nodes accessing blocked dunder or frame attributes."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _BLOCKED_ATTRIBUTES:
            raise AttributeError(f"access to attribute '{node.attr}' is not allowed in the sandbox")


def _safe_getattr(obj: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(name, str) and name in _BLOCKED_ATTRIBUTES:
        raise AttributeError(f"access to attribute '{name}' is not allowed in the sandbox")
    if default is _MISSING:
        return getattr(obj, name)
    return getattr(obj, name, default)


def _safe_hasattr(obj: Any, name: str) -> bool:
    if isinstance(name, str) and name in _BLOCKED_ATTRIBUTES:
        return False
    return hasattr(obj, name)


def _safe_setattr(obj: Any, name: str, value: Any) -> None:
    if isinstance(name, str) and name in _BLOCKED_ATTRIBUTES:
        raise AttributeError(f"access to attribute '{name}' is not allowed in the sandbox")
    setattr(obj, name, value)


def _safe_delattr(obj: Any, name: str) -> None:
    if isinstance(name, str) and name in _BLOCKED_ATTRIBUTES:
        raise AttributeError(f"access to attribute '{name}' is not allowed in the sandbox")
    delattr(obj, name)


class _FinalAnswerSignal(BaseException):
    """Internal control-flow signal raised by ``final_answer()``.
    Inherits from ``BaseException`` (not ``Exception``) so user code doing
    ``try: final_answer(x) except Exception: pass`` cannot swallow it.
    """

    def __init__(self, answer: str) -> None:
        super().__init__(answer)
        self.answer = answer


def _final_answer(answer: Any) -> Any:
    """Submit the final answer and stop executing the current snippet."""
    if answer is None:
        raise ValueError("final_answer() requires a non-empty answer, got None")
    text = str(answer)
    if not text.strip():
        raise ValueError("final_answer() requires a non-empty answer")
    raise _FinalAnswerSignal(text)

def _format_sandbox_traceback(exc: Exception) -> str:
    """Format an exception traceback hiding internal sandbox worker frames."""
    if isinstance(exc, SyntaxError):
        return "".join(traceback.format_exception_only(type(exc), exc)).strip()

    frames = traceback.extract_tb(exc.__traceback__)
    sandbox_start = next(
        (idx for idx, frame in enumerate(frames) if frame.filename == "<sandbox>"),
        None,
    )
    relevant_frames = frames[sandbox_start:] if sandbox_start is not None else []
    parts: list[str] = []
    if relevant_frames:
        parts.append("Traceback (most recent call last):\n")
        parts.extend(traceback.format_list(relevant_frames))
    parts.extend(traceback.format_exception_only(type(exc), exc))
    return "".join(parts).strip()

class SandboxWorker:
    """Worker maintaining state and executing code inside an isolated child process."""

    def __init__(
        self,
        reader: BinaryIO,
        writer: BinaryIO,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.reader = reader
        self.writer = writer
        self.config = config or {}
        self.namespace: dict[str, Any] = self._create_initial_namespace()

    def _create_initial_namespace(self) -> dict[str, Any]:
        """Create a fresh execution namespace.

        ``__builtins__`` is a per-namespace *copy* of the builtins module dict, so
        user code doing ``del __builtins__['isinstance']`` neither breaks the
        worker's own code (json, traceback, run_loop) nor survives a reset.
        ``__import__`` is replaced with an allowlist-enforcing import, and
        ``__loader__`` / ``__spec__`` (the ``BuiltinImporter``) are dropped so
        built-in modules cannot be loaded without going through it.
        """
        authorized = self.config.get("authorized_imports", DEFAULT_AUTHORIZED_IMPORTS)

        safe_builtins = {
            name: value
            for name, value in builtins.__dict__.items()
            if name not in _STRIPPED_BUILTINS
        }
        safe_builtins["__import__"] = create_safe_import(authorized)
        safe_builtins["getattr"] = _safe_getattr
        safe_builtins["hasattr"] = _safe_hasattr
        safe_builtins["setattr"] = _safe_setattr
        safe_builtins["delattr"] = _safe_delattr

        return {
            "__name__": "__main__",
            "__doc__": None,
            "__builtins__": safe_builtins,
            "final_answer": _final_answer,
        }

    def reset_namespace(self) -> None:
        """Reset the execution namespace to a clean initial state."""
        self.namespace = self._create_initial_namespace()

    def execute_code(self, code: str) -> ExecutionResult:
        """Execute Python code within the persistent namespace and capture all outputs."""
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        original_stdout = sys.stdout
        original_stderr = sys.stderr

        sys.stdout = stdout_buf
        sys.stderr = stderr_buf

        start_time = time.perf_counter()
        return_value_repr: str | None = None
        final_answer_value: str | None = None
        error_msg: str | None = None
        error_type: str | None = None
        terminated = False

        try:
            parsed = ast.parse(code)
            _validate_ast(parsed)
            # If code ends with an expression (e.g. 2 + 2), evaluate it to capture its value (REPL style)
            if parsed.body and isinstance(parsed.body[-1], ast.Expr):
                last_expr = parsed.body.pop()
                if parsed.body:
                    statements_code = compile(
                        ast.Module(body=parsed.body, type_ignores=[]),
                        filename="<sandbox>",
                        mode="exec",
                    )
                    exec(statements_code, self.namespace)  # noqa: S102 (exec is intentional: core mechanism of the sandbox)

                expr_code = compile(
                    ast.Expression(body=last_expr.value),
                    filename="<sandbox>",
                    mode="eval",
                )
                val = eval(expr_code, self.namespace)
                if val is not None:
                    return_value_repr = repr(val)
            else:
                compiled = compile(code, filename="<sandbox>", mode="exec")
                exec(compiled, self.namespace)  # noqa: S102 (exec is intentional: core mechanism of the sandbox)
        except _FinalAnswerSignal as sig:
            final_answer_value = sig.answer
        except Exception as exc: # noqa: BLE001 (capture user exceptions as observations)
            error_type = type(exc).__name__
            error_msg = _format_sandbox_traceback(exc)
        finally:
            elapsed = time.perf_counter() - start_time
            sys.stdout = original_stdout
            sys.stderr = original_stderr

        return ExecutionResult(
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
            return_value=return_value_repr,
            error=error_msg,
            error_type=error_type,
            execution_time=elapsed,
            terminated=terminated,
            final_answer=final_answer_value,
        )

    def _send(self, message: dict[str, Any]) -> None:
        self.writer.write(encode_ipc_message(message))
        self.writer.flush()

    def _send_error(self, message: str) -> None:
        self._send({"status": "error", "message": message})

    def run_loop(self) -> None:
        """Main IPC loop handling incoming commands until shutdown or EOF."""
        while True:
            try:
                payload = self.reader.readline()
            except (OSError, KeyboardInterrupt):
                break
            if not payload:
                break

            try:
                message = decode_ipc_message(payload)
            except (ValueError, TypeError) as exc:
                self._send_error(f"Malformed IPC payload: {exc}")
                continue

            cmd = message.get("cmd")
            if cmd == "shutdown":
                break
            if cmd == "reset":
                self.reset_namespace()
                self._send({"status": "ok"})
            elif cmd == "execute":
                try:
                    result = self.execute_code(message.get("code", ""))
                except KeyboardInterrupt as exc:
                    self._send(
                        {
                            "status": "signal",
                            "exception": "KeyboardInterrupt",
                            "message": str(exc),
                        }
                    )
                    break
                except SystemExit as exc:
                    code_val = (
                        exc.code
                        if isinstance(exc.code, (int, str, type(None)))
                        else str(exc.code)
                    )
                    self._send({"status": "signal", "exception": "SystemExit", "code": code_val})
                    break
                self._send({"status": "ok", "result": result.to_dict()})
                if result.terminated:
                    break
            else:
                self._send_error(f"Unknown IPC command: {cmd!r}")


def _detach_ipc_channel() -> tuple[BinaryIO, BinaryIO]:
    """Move the host pipes off fds 0/1 and point those fds at /dev/null.

    ``os.dup`` returns non-inheritable descriptors, so grandchildren spawned by
    user code do not receive the IPC channel either.
    """
    ipc_in = os.dup(0)
    ipc_out = os.dup(1)
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 0)
    os.dup2(devnull, 1)
    os.close(devnull)
    return os.fdopen(ipc_in, "rb"), os.fdopen(ipc_out, "wb")


def main(argv: list[str] | None = None) -> int:
    """Entrypoint executed inside the spawned worker subprocess."""
    args = sys.argv[1:] if argv is None else argv
    config = json.loads(args[0]) if args else {}
    reader, writer = _detach_ipc_channel()
    try:
        SandboxWorker(reader=reader, writer=writer, config=config).run_loop()
    finally:
        reader.close()
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
