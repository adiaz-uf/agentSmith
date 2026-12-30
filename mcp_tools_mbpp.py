"""MCP tool server for MBPP tasks: runs candidate solutions against assert tests.

Usage:
    python mcp_tools_mbpp.py                  # stdio (default)
    python mcp_tools_mbpp.py --http --port N  # streamable HTTP

The candidate code is untrusted, so it never runs inside the server process. Each
`run_tests` call spawns one child process (`python mcp_tools_mbpp.py --child`) that
receives the payload as JSON on stdin and prints the results as JSON on its last
stdout line. A timeout kills the child if it hangs.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys

from mcp.server.mcpserver import MCPServer

DEFAULT_TIMEOUT_S = 10.0  # whole child process (code + all asserts)
MAX_OUTPUT_CHARS = 1000  # keep `output` short: it goes into the LLM prompt
MAX_REPR_CHARS = 200  # truncate "got <value>" reprs
MAX_STDERR_CHARS = 500

server = MCPServer("mbpp-tools")


# ---------------------------------------------------------------------------
# Runs INSIDE the child process
# ---------------------------------------------------------------------------


def _lhs_value(assertion: str, namespace: dict) -> str | None:
    """Return repr of the left side of `assert A == B`, or None if not applicable."""
    try:
        node = ast.parse(assertion).body[0]
    except (SyntaxError, IndexError):
        return None
    test = getattr(node, "test", None)
    if not (
        isinstance(node, ast.Assert)
        and isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
    ):
        return None
    try:
        value = eval(ast.unparse(test.left), namespace)
    except Exception:
        return None
    return repr(value)[:MAX_REPR_CHARS]


def _child_main() -> None:
    """Entry point of the child process (`--child`).

    Reads {"code", "test_list", "test_imports"} as JSON from stdin and prints one of:
      {"stage": "setup", "error": "SyntaxError: ..."}
      {"stage": "tests", "results": [{"assertion": str, "passed": bool, "error": str|None}]}
    Candidate prints are redirected to stderr, so stdout only carries this JSON.
    """
    payload = json.load(sys.stdin)
    result_out, sys.stdout = sys.stdout, sys.stderr
    # `__name__` keeps `if __name__ == "__main__":` blocks in candidate code from raising.
    namespace: dict = {"__name__": "__candidate__"}
    try:
        for line in payload.get("test_imports", []):
            exec(line, namespace)
        exec(payload["code"], namespace)
    except Exception as e:
        print(json.dumps({"stage": "setup", "error": f"{type(e).__name__}: {e}"}), file=result_out)
        return

    results = []
    for assertion in payload["test_list"]:
        try:
            exec(assertion, namespace)
            results.append({"assertion": assertion, "passed": True, "error": None})
        except AssertionError:
            got = _lhs_value(assertion, namespace)
            error = f"got {got}" if got is not None else "assertion failed"
            results.append({"assertion": assertion, "passed": False, "error": error})
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            results.append({"assertion": assertion, "passed": False, "error": error})
    print(json.dumps({"stage": "tests", "results": results}), file=result_out)


# ---------------------------------------------------------------------------
# Runs in the SERVER process
# ---------------------------------------------------------------------------


def _execute(code: str, test_list: list[str], test_imports: list[str], timeout: float) -> dict:
    """Run the candidate in a child process and return its parsed result.

    Never raises for candidate failures: timeouts and hard crashes come back as
    {"stage": "timeout" | "crash", "error": str} so the server stays alive.
    """
    payload = {"code": code, "test_list": test_list, "test_imports": test_imports}
    try:
        proc = subprocess.run(
            [sys.executable, __file__, "--child"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,  # a failing candidate is a result, not an error
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"stage": "timeout", "error": f"Timed out after {timeout}s"}

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    try:
        result = json.loads(lines[-1])
        if isinstance(result, dict) and "stage" in result:
            return result
    except (IndexError, json.JSONDecodeError):
        pass
    detail = proc.stderr.strip()[-MAX_STDERR_CHARS:] or f"exit code {proc.returncode}"
    return {"stage": "crash", "error": detail}


def _format_output(result: dict) -> str:
    """Short LLM-readable summary: pass count plus one line per failing assertion."""
    if result["stage"] != "tests":
        text = f"{result['stage']} error: {result.get('error', '')}"
    else:
        results = result["results"]
        passed = sum(r["passed"] for r in results)
        lines = [f"{passed}/{len(results)} passed"]
        lines += [f"FAIL: {r['assertion']} -> {r['error']}" for r in results if not r["passed"]]
        text = "\n".join(lines)
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + "... (truncated)"
    return text


@server.tool()
def run_tests(code: str, test_list: list[str], test_imports: list[str] | None = None) -> str:
    """Run a candidate solution against MBPP assert statements.

    Returns a JSON string: {"success": bool, "output": str, "passed": int, "total": int}.
    """
    result = _execute(code, test_list, test_imports or [], DEFAULT_TIMEOUT_S)
    passed = sum(r["passed"] for r in result.get("results", []))
    total = len(test_list)
    success = result["stage"] == "tests" and passed == total
    return json.dumps(
        {"success": success, "output": _format_output(result), "passed": passed, "total": total}
    )


def main(argv: list[str] | None = None) -> None:
    """CLI: stdio by default, --http for streamable HTTP, --child for the internal runner."""
    parser = argparse.ArgumentParser(description="MBPP MCP tool server.")
    parser.add_argument("--http", action="store_true", help="Serve over streamable HTTP.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000).")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child:
        _child_main()
    elif args.http:
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
