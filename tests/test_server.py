"""Offline tests for MCP server tools, prompts, resources, and health route."""

from __future__ import annotations

import json

import pytest
from starlette.testclient import TestClient

import server

SAMPLE_HTML = """<!DOCTYPE html>
<html><head><title>Citation Testing Page</title></head>
<body><article>
<h1>Citation Testing Page</h1>
<p>Grounding ensures every factual statement links directly to an exact numbered passage extracted from the source document.</p>
<p>Inline citations make it straightforward for readers to audit generated summaries against verbatim text.</p>
</article></body></html>
"""


@pytest.fixture(autouse=True)
def _reset_store() -> None:
    server.store = server.NotebookStore()


def test_health_endpoint_reports_ok() -> None:
    client = TestClient(server.app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "status": "ok",
        "server": "web-notebook-mcp",
        "pages": 0,
        "chunks": 0,
    }


def test_study_and_ogren_prompts_match() -> None:
    en = server.study_prompt("https://example.com/doc", crawl_sublinks="true")
    tr = server.ogren_prompt("https://example.com/doc", crawl_sublinks="evet")
    assert en == tr
    assert "ingest_url(url='https://example.com/doc', crawl_sublinks=True)" in en


@pytest.mark.asyncio
async def test_ingest_query_and_render_widget_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_fetch(url: str) -> tuple[str, str]:
        return url, SAMPLE_HTML

    monkeypatch.setattr(server, "fetch_html", fake_fetch)

    ingested = await server.ingest_url("https://example.com/citations")
    assert ingested["ok"] is True
    assert ingested["total_notebook_pages"] == 1
    assert ingested["total_notebook_chunks"] >= 2

    queried = await server.query_notebook("Why are inline citations useful?")
    assert queried["ok"] is True
    assert queried["citations"]
    assert queried["grounding_instruction"] == server.STRICT_GROUNDING_INSTRUCTION

    widget_result = await server.render_study_widget("https://example.com/citations")
    assert not widget_result.is_error
    structured = widget_result.structured_content
    assert structured is not None
    assert structured["title"] == "Citation Testing Page"
    assert structured["citations"]
    assert json.dumps(structured)

    page_id = ingested["page"]["page_id"]
    md = server.read_notebook_page(page_id)
    assert "# Citation Testing Page" in md
    assert "[1]" in md


@pytest.mark.asyncio
async def test_query_and_render_handle_empty_notebook() -> None:
    queried = await server.query_notebook("anything")
    assert queried["ok"] is False
    assert queried["citations"] == []

    widget_result = await server.render_study_widget()
    assert widget_result.is_error is True
