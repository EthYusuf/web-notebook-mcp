"""Web Notebook MCP server for grounded web learning and cited study cards.

Uses the official MCP Python SDK v2 ``MCPServer`` (formerly ``FastMCP`` in
``mcp<2``), the in-core ``mcp.server.apps`` extension, and
``openai-mcp-extensions`` for ChatGPT ``@study-url`` composer mentions and UI
resource metadata. Served over Streamable HTTP at ``/mcp``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import Any

import httpx
from mcp.server.apps import APP_MIME_TYPE, Apps
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.context import Context
from mcp.server.mcpserver.resources import TextResource
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import CallToolResult, ResourceLink, TextContent, ToolAnnotations
from openai_mcp_extensions import (
    OpenAIExtensions,
    OpenAIMentions,
    OpenAIMentionSearchParams,
    OpenAIMentionSearchResult,
    OpenAIThreadEntrypoint,
    OpenAIUiResourceMetadata,
    OpenAIUiToolMetadata,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from extractor import (
    MAX_SUBLINKS,
    NotebookStore,
    PageRecord,
    extract_sublinks,
    fetch_html,
    normalize_url,
)

WIDGET_URI = "ui://web-notebook/study-card.html"
WIDGET_PATH = Path(__file__).with_name("widget.html")
WIDGET_HTML = WIDGET_PATH.read_text(encoding="utf-8")

STRICT_GROUNDING_INSTRUCTION = (
    "Answer the user's question strictly using ONLY the numbered source passages "
    "in 'citations'. Cite every factual claim inline using exact bracketed chunk "
    "IDs (for example [1] or [2]). Do not add outside knowledge or speculate. "
    "If the provided passages do not answer the question, explicitly state that "
    "the ingested sources do not contain that information."
)

store = NotebookStore()
apps = Apps()
mentions = OpenAIMentions(
    search_hint="Mention @study-url or search ingested notebook pages"
)

WIDGET_RESOURCE_META = {
    "ui": {"prefersBorder": True},
    **OpenAIUiResourceMetadata(
        available_display_modes=["inline", "fullscreen"],
        preferred_display_mode="inline",
    ).to_meta(),
}

apps.add_resource(
    TextResource(
        uri=WIDGET_URI,
        name="study_card_widget",
        title="Web Notebook Study Card",
        description=(
            "Interactive 3-tab study card (Executive Summary, Key Concepts, "
            "and Interactive Self-Quiz) hydrated from ingested webpage chunks."
        ),
        mime_type=APP_MIME_TYPE,
        meta=WIDGET_RESOURCE_META,
        text=WIDGET_HTML,
    )
)


@mentions.search
async def search_study_mentions(
    params: OpenAIMentionSearchParams,
    _ctx: Context[Any, Any],
) -> OpenAIMentionSearchResult:
    """Power ChatGPT composer ``@study-url`` mentions for ingested pages."""
    query = params.query.strip().lower()
    items: list[ResourceLink] = []

    if not query or query in {"study", "study-url", "ogren", "url"}:
        items.append(
            ResourceLink(
                uri="notebook://workflow/study-url",
                name="@study-url",
                title="Study a URL (/ogren)",
                description=(
                    "Ingest a webpage with ingest_url, render its 3-tab study card, "
                    "and answer questions with inline [n] citations."
                ),
                mime_type="text/markdown",
            )
        )

    for page in store.list_pages():
        haystack = f"{page.title} {page.url} {page.domain}".lower()
        if query and query not in haystack and query not in {"study", "study-url"}:
            continue
        items.append(
            ResourceLink(
                uri=f"notebook://page/{page.page_id}",
                name=page.title,
                title=page.title,
                description=f"{page.domain} · {len(page.chunk_ids)} cited chunks",
                mime_type="text/markdown",
            )
        )

    return OpenAIMentionSearchResult(items=items[:10])


@apps.tool(
    resource_uri=WIDGET_URI,
    name="render_study_widget",
    title="Render interactive study card",
    annotations=ToolAnnotations(
        title="Render study card",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    meta={
        "openai/outputTemplate": WIDGET_URI,
        "openai/toolInvocation/invoking": "Building interactive study card…",
        "openai/toolInvocation/invoked": "Study card ready.",
        **OpenAIUiToolMetadata(entrypoints=[OpenAIThreadEntrypoint()]).to_meta(),
    },
)
async def render_study_widget(url: str = "") -> CallToolResult:
    """Render an interactive 3-tab HTML study card inside the ChatGPT conversation.

    Displays Executive Summary, Key Concepts, and an Interactive Self-Quiz
    derived from the ingested webpage, with clickable inline ``[n]`` citation
    badges that reveal the verbatim source passage.

    Args:
        url: Previously ingested URL to render. If omitted, renders the most
            recently ingested webpage in the session notebook.
    """
    page = store.get_page(url) if url.strip() else store.get_latest_page()
    if page is None:
        message = (
            f"URL '{url}' has not been ingested yet. Call ingest_url first."
            if url.strip()
            else "No webpages are in the notebook yet. Call ingest_url first."
        )
        return CallToolResult(
            content=[TextContent(type="text", text=message)],
            is_error=True,
        )

    payload = _build_widget_payload(page)
    fallback_text = (
        f"Study card for {page.title} ({page.url})\n\n"
        f"TL;DR: {page.tldr}\n"
        f"Key concepts: {len(page.concepts)} · Quiz questions: {len(page.quiz)} · "
        f"Cited chunks: {len(page.chunk_ids)}\n"
        "Use query_notebook for grounded follow-up questions with [n] citations."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=fallback_text)],
        structured_content=payload,
    )


mcp = MCPServer(
    name="web-notebook-mcp",
    title="Web Notebook (@study-url / /ogren)",
    description=(
        "NotebookLM-style interactive web learning and citation assistant. "
        "Ingests webpages into numbered passages, enforces strictly grounded "
        "answers with inline [n] citations, and renders an interactive HTML "
        "study card inside ChatGPT."
    ),
    instructions=(
        "For @study-url, /study, or /ogren requests: (1) call ingest_url with "
        "the user's URL, (2) call render_study_widget to display the interactive "
        "3-tab study card, and (3) use query_notebook for follow-up questions, "
        "answering strictly from the returned passages with inline [n] citations."
    ),
    version="1.0.0",
    **OpenAIExtensions.server_options(apps, mentions),
)


def _summarize_page(page: PageRecord) -> dict[str, Any]:
    return {
        "page_id": page.page_id,
        "url": page.url,
        "title": page.title,
        "domain": page.domain,
        "word_count": page.word_count,
        "reading_minutes": page.reading_minutes,
        "chunk_count": len(page.chunk_ids),
        "chunk_id_range": (
            f"[{page.chunk_ids[0]}]–[{page.chunk_ids[-1]}]"
            if page.chunk_ids
            else "none"
        ),
        "headings": page.headings,
        "sublinks": page.sublinks,
    }


def _build_widget_payload(page: PageRecord) -> dict[str, Any]:
    chunks = store.get_chunks(page.chunk_ids)
    return {
        "url": page.url,
        "title": page.title,
        "domain": page.domain,
        "wordCount": page.word_count,
        "readingMinutes": page.reading_minutes,
        "chunkCount": len(chunks),
        "crawledSources": page.sublinks,
        "tldr": page.tldr,
        "highlights": page.highlights,
        "keyConcepts": page.concepts,
        "quiz": page.quiz,
        "citations": [chunk.to_citation_dict() for chunk in chunks],
    }


@mcp.tool(
    name="ingest_url",
    title="Ingest webpage into notebook",
    annotations=ToolAnnotations(
        title="Ingest webpage",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
    meta={
        "openai/toolInvocation/invoking": "Extracting clean content and citations…",
        "openai/toolInvocation/invoked": "Webpage added to notebook.",
    },
)
async def ingest_url(url: str, crawl_sublinks: bool = False) -> dict[str, Any]:
    """Fetch a webpage, strip boilerplate HTML, and store numbered citation chunks.

    Use this tool first whenever the user shares a URL or invokes ``@study-url``
    or ``/ogren``. Extracts high-signal Markdown/text to save context tokens and
    assigns globally unique paragraph IDs (``[1]``, ``[2]``, ...) for exact
    inline citation tracking.

    Args:
        url: Public HTTP or HTTPS webpage URL to fetch and analyze.
        crawl_sublinks: When True, also safely fetches up to 3 relevant internal
            links from the same domain and adds their chunks to the notebook.
    """
    try:
        normalized = normalize_url(url)
        final_url, html = await fetch_html(normalized)
    except (ValueError, httpx.HTTPError) as exc:
        return {"ok": False, "error": str(exc), "url": url}

    discovered_sublinks: list[str] = []
    crawled_pages: list[dict[str, Any]] = []
    skipped_sublinks: list[dict[str, str]] = []

    if crawl_sublinks:
        discovered_sublinks = extract_sublinks(html, final_url, limit=MAX_SUBLINKS)
        if discovered_sublinks:
            results = await asyncio.gather(
                *(fetch_html(link) for link in discovered_sublinks),
                return_exceptions=True,
            )
            for link, result in zip(discovered_sublinks, results, strict=True):
                if isinstance(result, BaseException):
                    skipped_sublinks.append({"url": link, "reason": str(result)})
                    continue
                sub_url, sub_html = result
                sub_record = store.ingest_html(sub_url, sub_html)
                crawled_pages.append(_summarize_page(sub_record))

    page = store.ingest_html(
        final_url,
        html,
        sublinks=[item["url"] for item in crawled_pages],
    )
    chunks = store.get_chunks(page.chunk_ids)

    return {
        "ok": True,
        "page": _summarize_page(page),
        "crawled_subpages": crawled_pages,
        "skipped_sublinks": skipped_sublinks,
        "preview_citations": [chunk.to_citation_dict() for chunk in chunks[:5]],
        "total_notebook_pages": len(store.list_pages()),
        "total_notebook_chunks": store.chunk_count,
        "next_step": (
            f"Call render_study_widget(url='{page.url}') to show the interactive "
            "study card, or query_notebook(question=...) for cited Q&A."
        ),
    }


@mcp.tool(
    name="query_notebook",
    title="Query ingested notebook sources",
    annotations=ToolAnnotations(
        title="Query notebook",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    meta={
        "openai/toolInvocation/invoking": "Searching cited notebook passages…",
        "openai/toolInvocation/invoked": "Retrieved grounded citations.",
    },
)
async def query_notebook(question: str) -> dict[str, Any]:
    """Retrieve relevant numbered passages from ingested URLs with strict grounding.

    Always call this tool before answering questions about ingested webpages so
    your response cites exact chunk IDs (``[1]``, ``[2]``, ...) and stays
    strictly grounded in the stored sources.

    Args:
        question: The user's question about the ingested webpage(s).
    """
    if store.chunk_count == 0:
        return {
            "ok": False,
            "error": (
                "No webpages have been ingested yet. Call ingest_url(url=...) first."
            ),
            "citations": [],
        }

    ranked = store.search_chunks(question, top_k=6)
    citations = [chunk.to_citation_dict(score=score) for chunk, score in ranked]
    source_urls = sorted({item["url"] for item in citations})

    return {
        "ok": True,
        "question": question,
        "grounding_instruction": STRICT_GROUNDING_INSTRUCTION,
        "citations": citations,
        "source_urls": source_urls,
        "total_chunks_searched": store.chunk_count,
    }


def _build_study_prompt(url: str, crawl_sublinks: str = "false") -> str:
    crawl_flag = crawl_sublinks.strip().lower() in {"true", "1", "yes", "evet"}
    return (
        f"Use web-notebook-mcp to study {url}. "
        f"First call ingest_url(url='{url}', crawl_sublinks={crawl_flag}). "
        f"Then call render_study_widget(url='{url}') to render the interactive "
        "study card. Finally, give a concise grounded overview citing exact "
        "chunk IDs like [1], [2] and invite follow-up questions."
    )


@mcp.prompt(
    name="study",
    title="Study URL (/study)",
    description=(
        "Ingest a webpage, render the interactive study card widget, and summarize "
        "its core points strictly with inline [n] citations."
    ),
)
def study_prompt(url: str, crawl_sublinks: str = "false") -> str:
    """Guide MCP clients through the ``/study`` grounded webpage workflow."""
    return _build_study_prompt(url, crawl_sublinks)


@mcp.prompt(
    name="ogren",
    title="Study URL (/ogren)",
    description=(
        "Turkish alias for /study: ingest a webpage, render the interactive study "
        "card widget, and summarize strictly with inline [n] citations."
    ),
)
def ogren_prompt(url: str, crawl_sublinks: str = "false") -> str:
    """Guide ChatGPT through the ``/ogren`` grounded webpage learning workflow."""
    return _build_study_prompt(url, crawl_sublinks)


@mcp.resource(
    "notebook://page/{page_id}",
    name="notebook_page",
    title="Ingested Notebook Page",
    description="Token-efficient Markdown and numbered citations for an ingested URL.",
    mime_type="text/markdown",
)
def read_notebook_page(page_id: str) -> str:
    """Serve an ingested page's clean Markdown when referenced by ``@study-url``."""
    page = store.get_page_by_id(page_id)
    if page is None:
        raise ValueError(f"Unknown notebook page id: {page_id}")
    chunks = store.get_chunks(page.chunk_ids)
    cited_body = "\n\n".join(f"[{c.id}] ({c.section}) {c.text}" for c in chunks)
    return f"# {page.title}\n\nSource: {page.url}\n\n{cited_body}"


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    """Lightweight readiness probe for local tunneling and deployment checks."""
    return JSONResponse(
        {
            "status": "ok",
            "server": "web-notebook-mcp",
            "pages": len(store.list_pages()),
            "chunks": store.chunk_count,
        }
    )


def _transport_security() -> TransportSecuritySettings:
    """Allow tunnel hosts during local dev; enforce strict allowlists when set."""
    raw_hosts = os.getenv("MCP_ALLOWED_HOSTS", "").strip()
    if not raw_hosts:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    allowed_hosts = [item.strip() for item in raw_hosts.split(",") if item.strip()]
    raw_origins = os.getenv("MCP_ALLOWED_ORIGINS", "").strip()
    allowed_origins = [item.strip() for item in raw_origins.split(",") if item.strip()]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        validate_origin=bool(allowed_origins),
    )


app: Starlette = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    transport_security=_transport_security(),
)


def main(argv: list[str] | None = None) -> None:
    """Run ``web-notebook-mcp`` over Streamable HTTP (default) or ``stdio``."""
    parser = argparse.ArgumentParser(
        prog="web-notebook-mcp",
        description="Grounded webpage learning & inline-citation MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=("streamable-http", "stdio"),
        default=os.getenv("MCP_TRANSPORT", "streamable-http"),
        help="MCP transport mode (default: streamable-http).",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "127.0.0.1"),
        help="Bind address for Streamable HTTP mode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="TCP port for Streamable HTTP mode (default: 8000).",
    )
    args = parser.parse_args(argv)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
        return

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
