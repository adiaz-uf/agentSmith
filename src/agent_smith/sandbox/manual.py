"""Sandbox execution manual generation from live MCP tool schemas and configuration."""

from __future__ import annotations

import inspect
import logging
import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from mcp.types import Tool

from agent_smith.core.models import SandboxConfig
from agent_smith.mcp_client.client import MCPClient
from agent_smith.mcp_client.tool_wrappers import (
    create_tool_signature,
    discover_tools,
    sanitize_identifier,
    tool_namespace_names,
)

__all__ = [
    "estimate_tokens",
    "format_function",
    "format_tool_signature",
    "format_tools_manual",
    "generate_sandbox_manual",
]

logger = logging.getLogger(__name__)

Benchmark = Literal["mbpp", "swebench"]

FINAL_ANSWER_USAGE: dict[str, str] = {
    "mbpp": "Submit the complete solution source code as a string: `final_answer(code)`.",
    "swebench": "Submit the repository diff once your fix is in place: `final_answer(get_patch())`.",
}


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 chars/token). ponytail: heuristic; use the model tokenizer if budgets get tight."""
    return (len(text) + 3) // 4


def _render(name: str, sig: inspect.Signature | str, doc: str | None, compact: bool) -> str:
    head = f"def {name}{sig} -> Any:"
    if compact:
        first = (doc or "").strip().splitlines()[:1]
        return f"{head} ...  # {first[0]}" if first else f"{head} ..."
    # Docs come from an unknown server: escape triple quotes and indent every line.
    q = '"""'
    body = (doc or "No description provided.").strip().replace(q, r"\"\"\"")
    return f"{head}\n" + textwrap.indent(q + body + q, "    ")


def format_tool_signature(tool: Tool, name: str | None = None, *, compact: bool = False) -> str:
    """Format an MCP tool as the Python function signature + docstring the sandbox exposes."""
    fn_name = name or sanitize_identifier(tool.name)
    return _render(fn_name, create_tool_signature(tool), tool.description, compact)


def format_function(name: str, fn: Callable[..., Any], *, compact: bool = False) -> str:
    """Format a function injected in the sandbox (MCP wrapper or helper) by its namespace name."""
    return _render(name, inspect.signature(fn, eval_str=True), inspect.getdoc(fn), compact)


def format_tools_manual(
    tools: Sequence[Tool] | Mapping[str, Callable[..., Any]] | None, *, compact: bool = False
) -> str:
    """Format tool signatures into one block.

    Pass the ``{name: function}`` mapping that was actually injected in the sandbox
    (``ToolRegistry.sync_tools()``) so the manual can't document missing functions.
    """
    if not tools:
        return "No external tools available."
    if isinstance(tools, Mapping):
        return "\n\n".join(format_function(n, f, compact=compact) for n, f in tools.items())
    return "\n\n".join(
        format_tool_signature(t, n, compact=compact) for n, t in tool_namespace_names(tools)
    )


def _context_block(client: MCPClient, *, resources: bool, prompts: bool) -> str:
    """Document the server's resources and prompts (only for helpers actually injected)."""
    sections: list[str] = []
    if resources:
        try:
            items = client.list_resources()
        except Exception as exc:  # noqa: BLE001 - servers may not support resources at all
            logger.debug("Server exposes no resources: %s", exc)
            items = []
        if items:
            lines = "\n".join(f"- `{r.uri}`: {r.description or r.name}" for r in items)
            sections.append(
                "### Available Resources\nRead them with `read_resource(uri)`:\n" + lines
            )
    if prompts:
        try:
            items = client.list_prompts()
        except Exception as exc:  # noqa: BLE001 - servers may not support prompts at all
            logger.debug("Server exposes no prompts: %s", exc)
            items = []
        if items:
            lines = "\n".join(
                f"- `{p.name}({', '.join(a.name for a in p.arguments or [])})`: "
                f"{p.description or ''}"
                for p in items
            )
            sections.append(
                "### Available Prompts\nRender them with `get_prompt(name, **arguments)`:\n" + lines
            )
    return "".join(f"\n{s}\n" for s in sections)


def generate_sandbox_manual(
    tools: Sequence[Tool] | Mapping[str, Callable[..., Any]] | None = None,
    config: SandboxConfig | None = None,
    *,
    client: MCPClient | None = None,
    benchmark: Benchmark | None = None,
    compact: bool = False,
) -> str:
    """Generate the Markdown sandbox manual for the LLM system prompt.

    ``tools`` should be the ``{name: function}`` mapping returned by
    ``ToolRegistry.sync_tools()``: names, signatures and helpers then match the sandbox
    exactly. Without ``tools``, a ``client`` is discovered live. Resources/prompts are
    documented only when the ``read_resource``/``get_prompt`` helpers are in ``tools``.
    ``compact`` drops docstrings, context and limits (the manual is re-sent every step, and MBPP
    has a cumulative input-token budget). The estimated token count is logged.
    """
    if tools is None and client is not None:
        tools = discover_tools(client)
    cfg = config if config is not None else SandboxConfig()

    names = set(tools) if isinstance(tools, Mapping) else set()
    context_block = ""
    if client is not None and not compact:
        context_block = _context_block(
            client, resources="read_resource" in names, prompts="get_prompt" in names
        )

    final_usage = FINAL_ANSWER_USAGE.get(benchmark or "", "")
    rules = (
        "- Variables, imports and functions persist between steps.\n"
        "- Only what you `print()` shows up in the next observation."
    )
    manual = f"""# Sandbox Execution Manual

## Protocol
Write executable Python code in each step to solve the problem.
{rules}

### Completion
- `final_answer(answer: Any) -> None`: submit your final answer and end the task. {final_usage}

### Available Tools
```python
{format_tools_manual(tools, compact=compact)}
```
{context_block}"""
    allowed_imports = ", ".join(sorted(cfg.authorized_imports)) or "None"
    allowed_dirs = ", ".join(sorted(cfg.allowed_directories)) or "None"
    if compact:
        manual += f"\nAllowed imports: {allowed_imports}\n"
    else:
        manual += f"""
## Security & Constraints
- **Execution Timeout**: {cfg.max_execution_time_seconds} seconds per step.
- **Memory Limit**: {cfg.max_memory_mb} MB.
- **Tool Output Limit**: {cfg.max_tool_output_chars} characters per tool/resource call; longer output keeps its head and tail around an `[output truncated: ...]` notice.
- **Tool Errors**: a failing tool raises `MCPToolCallError` with the reason; wrap calls in `try/except Exception` to recover.
- **Allowed Imports**: {allowed_imports}
- **Allowed Directories**: {allowed_dirs}
- **Network**: Strict isolation (no inbound or outbound connections).
"""
    logger.info("Sandbox manual: ~%d tokens (compact=%s)", estimate_tokens(manual), compact)
    return manual
