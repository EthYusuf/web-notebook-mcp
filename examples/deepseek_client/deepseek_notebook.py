"""Grounded web learning client powered by the DeepSeek API and web-notebook-mcp.

Connects to ``web-notebook-mcp`` over ``stdio`` (default) or Streamable HTTP,
converts its MCP tools into OpenAI-compatible function definitions, and calls
the DeepSeek API (``https://api.deepseek.com``) so every answer is grounded in
numbered ``[n]`` source passages.

Usage:
    export DEEPSEEK_API_KEY="sk-..."
    python examples/deepseek_client/deepseek_notebook.py \
        --url https://docs.python.org/3/tutorial/introduction.html \
        --question "What are the main built-in sequence types covered?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from openai import AsyncOpenAI

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = (
    "You are a grounded research assistant connected to web-notebook-mcp. "
    "First call ingest_url with the user's URL (do not guess page contents). "
    "Then call query_notebook to retrieve numbered passages before answering. "
    "Cite every factual claim inline using exact bracketed chunk IDs such as "
    "[1] or [2]. If the ingested passages do not contain the answer, state "
    "that explicitly."
)


def mcp_tools_to_openai_tools(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Convert MCP ``Tool`` objects into OpenAI/DeepSeek function-calling schemas."""
    converted: list[dict[str, Any]] = []
    for tool in mcp_tools:
        raw_schema = getattr(tool, "input_schema", None)
        if raw_schema is None:
            raw_schema = getattr(tool, "inputSchema", None)
        schema = dict(raw_schema) if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": (getattr(tool, "description", None) or "").strip(),
                    "parameters": schema,
                },
            }
        )
    return converted


def extract_tool_text(call_result: Any) -> str:
    """Serialize an MCP ``CallToolResult`` into compact text for DeepSeek."""
    structured = getattr(call_result, "structured_content", None)
    if structured is None:
        structured = getattr(call_result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)

    parts: list[str] = []
    for item in getattr(call_result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts) if parts else "{}"


def _server_script_path() -> Path:
    return Path(__file__).resolve().parents[2] / "server.py"


async def run_tool_loop(
    session: ClientSession,
    client: AsyncOpenAI,
    model: str,
    url: str,
    question: str,
    *,
    crawl_sublinks: bool = False,
    max_rounds: int = MAX_TOOL_ROUNDS,
) -> str:
    """Run a bounded DeepSeek tool-calling loop over an active MCP session."""
    listed = await session.list_tools()
    openai_tools = mcp_tools_to_openai_tools(listed.tools)

    user_prompt = (
        f"Study this URL: {url} (crawl_sublinks={crawl_sublinks}).\n"
        f"Then answer this question strictly from the cited passages:\n{question}"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    for _ in range(max_rounds):
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=openai_tools,
            tool_choice="auto",
            temperature=0.1,
        )
        choice = response.choices[0].message
        tool_calls = getattr(choice, "tool_calls", None) or []
        if not tool_calls:
            return (choice.content or "").strip()

        messages.append(
            {
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                tool_output = json.dumps({"ok": False, "error": f"Invalid JSON args: {exc}"})
            else:
                result = await session.call_tool(tc.function.name, arguments=args)
                tool_output = extract_tool_text(result)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )

    raise RuntimeError(f"DeepSeek exceeded maximum tool-calling rounds ({max_rounds}).")


async def _run_with_stdio(args: argparse.Namespace, client: AsyncOpenAI) -> str:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(_server_script_path()), "--transport", "stdio"],
    )
    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        return await run_tool_loop(
            session,
            client,
            args.model,
            args.url,
            args.question,
            crawl_sublinks=args.crawl_sublinks,
        )


async def _run_with_http(args: argparse.Namespace, client: AsyncOpenAI) -> str:
    async with (
        streamable_http_client(args.server_url) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        return await run_tool_loop(
            session,
            client,
            args.model,
            args.url,
            args.question,
            crawl_sublinks=args.crawl_sublinks,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query any public webpage with inline [n] citations via DeepSeek + MCP."
    )
    parser.add_argument("--url", required=True, help="Public HTTP(S) URL to ingest and study.")
    parser.add_argument("--question", required=True, help="Question to answer strictly from citations.")
    parser.add_argument(
        "--crawl-sublinks",
        action="store_true",
        help="Also fetch up to 3 same-domain internal links.",
    )
    parser.add_argument(
        "--server-url",
        default="",
        help="Optional running Streamable HTTP MCP URL (e.g. http://127.0.0.1:8000/mcp). Uses stdio if omitted.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL),
        help=f"DeepSeek model ID (default: {DEFAULT_DEEPSEEK_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL),
        help=f"DeepSeek OpenAI-compatible API base URL (default: {DEFAULT_DEEPSEEK_BASE_URL}).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY environment variable is required.")

    client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)
    runner = _run_with_http if args.server_url else _run_with_stdio
    answer = asyncio.run(runner(args, client))
    print(answer)


if __name__ == "__main__":
    main()
