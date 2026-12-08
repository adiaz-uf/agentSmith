"""Tests for sandbox manual generation from live MCP tools and configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mcp.types import Tool

from agent_smith.core.models import SandboxConfig
from agent_smith.mcp_client import MCPClient
from agent_smith.mcp_client.tool_wrappers import ToolRegistry
from agent_smith.sandbox import (
    estimate_tokens,
    format_tool_signature,
    format_tools_manual,
    generate_sandbox_manual,
)

SERVER_A = """
from mcp.server.mcpserver import MCPServer
server = MCPServer("server-a")

@server.tool()
def add(a: int, b: int) -> int:
    \"\"\"Add two numbers.\"\"\"
    return a + b

@server.tool()
def echo(text: str) -> str:
    \"\"\"Echo text.\"\"\"
    return text

if __name__ == "__main__":
    server.run(transport="stdio")
"""

SERVER_B = """
from mcp.server.mcpserver import MCPServer
server = MCPServer("server-b")

@server.tool()
def multiply(x: int, y: int) -> int:
    \"\"\"Multiply two numbers.\"\"\"
    return x * y

@server.resource("docs://info")
def get_info() -> str:
    return "Server B info."

if __name__ == "__main__":
    server.run(transport="stdio")
"""


@pytest.fixture
def server_a_path(tmp_path: Path) -> Path:
    f = tmp_path / "server_a.py"
    f.write_text(SERVER_A, encoding="utf-8")
    return f


@pytest.fixture
def server_b_path(tmp_path: Path) -> Path:
    f = tmp_path / "server_b.py"
    f.write_text(SERVER_B, encoding="utf-8")
    return f


class TestToolSignatureFormatting:
    def test_format_signature_with_defaults_and_types(self):
        tool = Tool(
            name="query_data",
            description="Query database.",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "default": 20},
                    "query": {"type": "string"},
                },
                "required": ["query"],
            },
        )
        sig = format_tool_signature(tool)
        assert "def query_data(query: str, limit: int = 20) -> Any:" in sig
        assert '"""Query database."""' in sig

    def test_format_signature_empty_params(self):
        tool = Tool(name="ping", inputSchema={"type": "object"})
        sig = format_tool_signature(tool)
        assert "def ping() -> Any:" in sig

    def test_format_tools_manual_empty(self):
        assert format_tools_manual([]) == "No external tools available."
        assert format_tools_manual(None) == "No external tools available."


class TestSandboxManualGeneration:
    def test_manual_contains_protocol_and_final_answer(self):
        manual = generate_sandbox_manual()
        assert "# Sandbox Execution Manual" in manual
        assert "final_answer(answer: Any) -> None" in manual
        assert "No external tools available." in manual
        assert "Execution Timeout" in manual
        assert "Memory Limit" in manual

    def test_manual_with_custom_config(self):
        cfg = SandboxConfig(
            max_execution_time_seconds=60,
            max_memory_mb=1024,
            authorized_imports=["json", "math", "re"],
            allowed_directories=["/testbed", "/tmp/agent"],
            max_tool_output_chars=5000,
        )
        manual = generate_sandbox_manual(config=cfg)
        assert "60 seconds per step." in manual
        assert "1024 MB." in manual
        assert "json, math, re" in manual
        assert "/testbed, /tmp/agent" in manual
        assert "5000 characters per tool/resource call" in manual

    def test_dynamic_server_switching(self, server_a_path: Path, server_b_path: Path):
        with MCPClient.from_stdio([sys.executable, str(server_a_path)]) as client_a:
            manual_a = generate_sandbox_manual(client=client_a)
            assert "def add(a: int, b: int) -> Any:" in manual_a
            assert "def echo(text: str) -> Any:" in manual_a
            assert "def multiply" not in manual_a

        with MCPClient.from_stdio([sys.executable, str(server_b_path)]) as client_b:
            injected = ToolRegistry(expose_context=True).sync_tools(client_b)
            manual_b = generate_sandbox_manual(injected, client=client_b)
            assert "def multiply(x: int, y: int) -> Any:" in manual_b
            assert "def add" not in manual_b
            assert "def echo" not in manual_b
            assert "docs://info" in manual_b

    def test_manual_documents_prompts(self, tmp_path: Path):
        server = tmp_path / "prompt_server.py"
        server.write_text(
            "from mcp.server.mcpserver import MCPServer\n"
            "server = MCPServer('p')\n"
            "@server.prompt()\n"
            "def review(language: str) -> str:\n"
            '    """Review code."""\n'
            "    return language\n"
            "if __name__ == '__main__':\n"
            "    server.run(transport='stdio')\n",
            encoding="utf-8",
        )
        with MCPClient.from_stdio([sys.executable, str(server)]) as client:
            injected = ToolRegistry(expose_context=True).sync_tools(client)
            manual = generate_sandbox_manual(injected, client=client)
        assert "### Available Prompts" in manual
        assert "`review(language)`: Review code." in manual
        assert "### Available Resources" not in manual


class TestManualMatchesNamespace:
    def test_names_match_sandbox_wrappers(self):
        tools = [
            Tool(name="search.code", inputSchema={"type": "object"}),
            Tool(name="search_code", inputSchema={"type": "object"}),
            Tool(
                name="q",
                inputSchema={"type": "object", "properties": {"from": {"type": "string"}}},
            ),
        ]
        manual = format_tools_manual(tools)
        assert "def search_code() -> Any:" in manual
        assert "def search_code_() -> Any:" in manual
        assert "def q(from_: str | None = None) -> Any:" in manual

    def test_manual_documents_only_what_registry_injected(self):
        class FakeClient:
            def list_tools(self) -> list[Tool]:
                return [
                    Tool(name=n, inputSchema={"type": "object"}) for n in ("final_answer", "print")
                ]

        client = FakeClient()
        ns: dict = {"final_answer": lambda x: x}
        injected = ToolRegistry(namespace=ns).sync_tools(client)  # type: ignore[arg-type]
        manual = generate_sandbox_manual(injected, client=client)  # type: ignore[arg-type]
        assert "def final_answer_() -> Any:" in manual
        assert "def print_() -> Any:" in manual
        assert "def final_answer()" not in manual and "def print()" not in manual
        # Context helpers not injected -> not documented.
        assert "read_resource" not in manual and "get_prompt" not in manual


class TestRendering:
    def test_hostile_description_is_escaped_and_indented(self):
        tool = Tool(
            name="t", description='Line one.\nLine """two"""', inputSchema={"type": "object"}
        )
        out = format_tool_signature(tool)
        assert out == 'def t() -> Any:\n    """Line one.\n    Line \\"\\"\\"two\\"\\"\\""""'
        compile(out, "<manual>", "exec")

    def test_snapshot_fixed_tool_list(self):
        tools = [
            Tool(
                name="grep",
                description="Search files.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "max_count": {"type": "integer", "default": 50},
                        "glob": {"type": "string"},
                    },
                    "required": ["pattern", "path"],
                },
            ),
            Tool(
                name="get_patch",
                description="Return the repo diff.",
                inputSchema={"type": "object"},
            ),
        ]
        assert format_tools_manual(tools) == (
            "def grep(pattern: str, path: str, max_count: int = 50, glob: str | None = None) -> Any:\n"
            '    """Search files."""\n'
            "\n"
            "def get_patch() -> Any:\n"
            '    """Return the repo diff."""'
        )

    def test_compact_mode_is_smaller_and_signature_only(self):
        tools = [
            Tool(name="ping", description="Ping.\nMore detail.", inputSchema={"type": "object"})
        ]
        full = generate_sandbox_manual(tools)
        compact = generate_sandbox_manual(tools, compact=True)
        assert "def ping() -> Any: ...  # Ping." in compact
        assert "More detail" not in compact and "Execution Timeout" not in compact
        assert estimate_tokens(compact) < estimate_tokens(full)

    def test_benchmark_final_answer_usage_and_rules(self):
        mbpp = generate_sandbox_manual(benchmark="mbpp")
        swe = generate_sandbox_manual(benchmark="swebench")
        assert "final_answer(code)" in mbpp and "get_patch()" not in mbpp
        assert "final_answer(get_patch())" in swe
        assert "persist between steps" in mbpp and "print()" in mbpp
