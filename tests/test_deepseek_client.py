"""Offline unit tests for the DeepSeek MCP tool-calling client."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "deepseek_client"))

import deepseek_notebook as ds  # noqa: E402


class _FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self) -> SimpleNamespace:
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="ingest_url",
                    description="Fetch a webpage into chunks.",
                    input_schema={
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                ),
                SimpleNamespace(
                    name="query_notebook",
                    description="Search stored chunks.",
                    input_schema={
                        "type": "object",
                        "properties": {"question": {"type": "string"}},
                        "required": ["question"],
                    },
                ),
            ]
        )

    async def call_tool(self, name: str, arguments: dict) -> SimpleNamespace:
        self.calls.append((name, arguments))
        if name == "ingest_url":
            return SimpleNamespace(structured_content={"ok": True, "chunk_count": 2}, content=[])
        return SimpleNamespace(
            structured_content={
                "ok": True,
                "citations": [{"id": 1, "citation": "[1]", "text": "MCP connects models to tools."}],
            },
            content=[],
        )


class _FakeCompletions:
    def __init__(self) -> None:
        self.step = 0

    async def create(self, **kwargs):
        self.step += 1
        if self.step == 1:
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="ingest_url",
                    arguments=json.dumps({"url": "https://example.com/mcp"}),
                ),
            )
            msg = SimpleNamespace(content="", tool_calls=[tc])
        elif self.step == 2:
            tc = SimpleNamespace(
                id="call_2",
                function=SimpleNamespace(
                    name="query_notebook",
                    arguments=json.dumps({"question": "What does MCP do?"}),
                ),
            )
            msg = SimpleNamespace(content="", tool_calls=[tc])
        else:
            msg = SimpleNamespace(content="MCP connects models to tools [1].", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_mcp_tools_to_openai_tools_conversion() -> None:
    tool = SimpleNamespace(
        name="query_notebook",
        description="Search passages.",
        input_schema={"type": "object", "properties": {"question": {"type": "string"}}},
    )
    converted = ds.mcp_tools_to_openai_tools([tool])
    assert converted == [
        {
            "type": "function",
            "function": {
                "name": "query_notebook",
                "description": "Search passages.",
                "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
            },
        }
    ]


@pytest.mark.asyncio
async def test_run_tool_loop_executes_ingest_then_query() -> None:
    session = _FakeSession()
    client = _FakeClient()
    answer = await ds.run_tool_loop(
        session,  # type: ignore[arg-type]
        client,  # type: ignore[arg-type]
        model="deepseek-chat",
        url="https://example.com/mcp",
        question="What does MCP do?",
    )
    assert answer == "MCP connects models to tools [1]."
    assert session.calls == [
        ("ingest_url", {"url": "https://example.com/mcp"}),
        ("query_notebook", {"question": "What does MCP do?"}),
    ]
