"""MCP resources and prompts handling and sandbox namespace exposure."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

from mcp.types import Prompt, Resource

from agent_smith.mcp_client.client import MCPClient
from agent_smith.mcp_client.exceptions import MCPPromptError, MCPResourceError

__all__ = [
    "DEFAULT_MAX_OUTPUT_CHARS",
    "MCPContextBridge",
    "read_resource_content",
    "render_prompt",
    "truncate_output",
]

# Mirrors SandboxConfig.max_tool_output_chars; mcp_client stays independent of core.
DEFAULT_MAX_OUTPUT_CHARS = 20_000


def truncate_output(text: str, limit: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    """Keep the head (2/3) and tail (1/3) of over-long output, with an explicit notice.

    The tail matters: test failures and tracebacks usually sit at the end.
    """
    if len(text) <= limit:
        return text
    head, tail = text[: limit * 2 // 3], text[len(text) - limit // 3 :]
    notice = (
        f"[output truncated: showing first {len(head)} and last {len(tail)} of {len(text)} "
        f"characters ({text.count(chr(10)) + 1} lines); narrow the query, e.g. a line range, "
        "a file pattern or a more specific argument]"
    )
    return f"{head}\n{notice}\n{tail}"


def read_resource_content(
    client: MCPClient, uri: str, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS
) -> str:
    """Read resource by URI and return its text content, truncated to max_chars."""
    try:
        result = client.read_resource(uri)
    except Exception as exc:
        raise MCPResourceError(f"Failed to read resource '{uri}': {exc}") from exc

    chunks: list[str] = []
    for item in result.contents:
        if hasattr(item, "text") and item.text is not None:
            chunks.append(item.text)
        elif hasattr(item, "blob") and item.blob:
            chunks.append(_describe_blob(item.blob, getattr(item, "mimeType", None)))
    return truncate_output("\n".join(chunks), max_chars)


def _is_textual(mime: str | None) -> bool:
    mime = (mime or "").split(";")[0].strip().lower()
    return mime.startswith("text/") or mime in _TEXT_MIME or mime.endswith(("+json", "+xml"))


_TEXT_MIME = {"application/json", "application/xml", "application/javascript", "application/x-yaml"}


def _describe_blob(blob: str, mime: str | None) -> str:
    """Decode textual blobs; describe binary ones instead of dumping them."""
    try:
        data = base64.b64decode(blob)
    except ValueError:
        return f"[undecodable resource: {mime or 'unknown type'}]"
    if _is_textual(mime):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return f"[binary resource: {mime or 'application/octet-stream'}, {len(data)} bytes]"


def render_prompt(
    client: MCPClient,
    name: str,
    arguments: dict[str, str] | None = None,
    **kwargs: str,
) -> list[dict[str, Any]]:
    """Retrieve and render prompt messages ready for LLM consumption."""
    merged_args = dict(arguments or {})
    merged_args.update(kwargs)
    try:
        result = client.get_prompt(name, merged_args)
    except Exception as exc:
        raise MCPPromptError(f"Failed to get prompt '{name}': {exc}") from exc

    messages: list[dict[str, Any]] = []
    for msg in result.messages:
        content = msg.content
        text = getattr(content, "text", None)
        if text is None:
            # Embedded text resources carry their text one level down; anything else is binary.
            text = getattr(getattr(content, "resource", None), "text", None)
        if text is None:
            text = f"[{content.type} content omitted]"
        messages.append({"role": str(msg.role), "content": text})
    return messages


class MCPContextBridge:
    """Ergonomic bridge to query and expose MCP resources and prompts."""

    def __init__(
        self, client: MCPClient, *, max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    ) -> None:
        self._client = client
        self._max_output_chars = max_output_chars

    def list_resources(self) -> list[Resource]:
        """List all resources exposed by the MCP server."""
        try:
            return self._client.list_resources()
        except Exception as exc:
            raise MCPResourceError(f"Failed to list resources: {exc}") from exc

    def read_resource(self, uri: str) -> str:
        """Read a resource by URI and return its text content."""
        return read_resource_content(self._client, uri, self._max_output_chars)

    def list_prompts(self) -> list[Prompt]:
        """List all prompt templates exposed by the MCP server."""
        try:
            return self._client.list_prompts()
        except Exception as exc:
            raise MCPPromptError(f"Failed to list prompts: {exc}") from exc

    def render_prompt(
        self,
        name: str,
        arguments: dict[str, str] | None = None,
        **kwargs: str,
    ) -> list[dict[str, Any]]:
        """Render prompt template to standard message dictionaries."""
        return render_prompt(self._client, name, arguments=arguments, **kwargs)

    def get_prompt_text(
        self,
        name: str,
        arguments: dict[str, str] | None = None,
        **kwargs: str,
    ) -> str:
        """Render prompt template and concatenate message contents into a single string."""
        msgs = self.render_prompt(name, arguments=arguments, **kwargs)
        return "\n\n".join(m["content"] for m in msgs)

    def namespace_functions(self) -> dict[str, Callable[..., Any]]:
        """Sandbox-facing helpers for resources and prompts, keyed by namespace name.

        Plain functions (no bound methods, no bridge reference) so sandbox code can't walk
        ``__self__`` back to the bridge. ponytail: the closures still hold the client in a
        cell, same as tool wrappers; real isolation is the sandbox's dunder blocking.
        """
        return _helpers(self._client, self._max_output_chars)


def _helpers(client: MCPClient, max_chars: int) -> dict[str, Callable[..., Any]]:

    def list_resources() -> list[dict[str, Any]]:
        """List resources as {uri, name, description} dicts."""
        return [
            {"uri": str(r.uri), "name": r.name, "description": r.description}
            for r in MCPContextBridge(client).list_resources()
        ]

    def read_resource(uri: str) -> str:
        """Read a resource by URI and return its text content."""
        return read_resource_content(client, uri, max_chars)

    def list_prompts() -> list[dict[str, Any]]:
        """List prompt templates as {name, description, arguments} dicts."""
        return [
            {
                "name": p.name,
                "description": p.description,
                "arguments": [a.name for a in p.arguments or []],
            }
            for p in MCPContextBridge(client).list_prompts()
        ]

    def get_prompt(name: str, arguments: dict[str, str] | None = None, **kwargs: str) -> str:
        """Render a prompt template and return its messages joined as text."""
        return MCPContextBridge(client).get_prompt_text(name, arguments, **kwargs)

    return {
        "list_resources": list_resources,
        "read_resource": read_resource,
        "list_prompts": list_prompts,
        "get_prompt": get_prompt,
    }
