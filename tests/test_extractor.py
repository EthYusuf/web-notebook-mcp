"""Offline unit tests for HTML extraction, SSRF checks, chunking, and search."""

from __future__ import annotations

import pytest

from extractor import (
    NotebookStore,
    _validate_public_host,
    extract_sublinks,
    normalize_url,
    parse_html_to_sections,
)

SAMPLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <title>Model Context Protocol Guide</title>
  <script>window.tracking = "ignore-me";</script>
  <style>.ad { display: block; }</style>
</head>
<body>
  <nav><a href="/home">Home</a><a href="/login">Login</a></nav>
  <div class="cookie-banner">Accept cookies now!</div>
  <article>
    <h1>Model Context Protocol Guide</h1>
    <p>Model Context Protocol is an open standard that enables AI assistants to connect securely to external data sources, tools, and prompts.</p>
    <h2>Core Primitives</h2>
    <p>Tools let language models invoke structured actions such as fetching documentation or querying indexed databases.</p>
    <p>Resources provide read-only context such as Markdown documents, numbered citation chunks, and interactive HTML templates.</p>
    <ul>
      <li>Prompts define reusable workflow templates that guide models through multi-step tasks.</li>
    </ul>
    <p>Read more in the <a href="/docs/transport-security">Transport Security Guide</a> and <a href="/privacy">Privacy Policy</a>.</p>
    <p>External reference: <a href="https://example.org/other">Other Site</a>.</p>
  </article>
  <footer>Copyright 2026</footer>
</body>
</html>
"""


def test_normalize_url_strips_fragment_and_lowercases_host() -> None:
    assert (
        normalize_url("  HTTPS://EXAMPLE.COM/docs/intro#section-2 ")
        == "https://example.com/docs/intro"
    )
    assert normalize_url("https://example.com") == "https://example.com/"


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com/file",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "not-a-url",
        "https://",
    ],
)
def test_normalize_url_rejects_non_http_schemes(bad_url: str) -> None:
    with pytest.raises(ValueError):
        normalize_url(bad_url)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://localhost/admin",
        "http://localhost.localdomain/",
        "http://127.0.0.1:8000/secret",
        "http://10.0.0.1/internal",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.10/",
        "http://[::1]/",
    ],
)
async def test_validate_public_host_blocks_ssrf_targets(blocked_url: str) -> None:
    with pytest.raises(ValueError, match="Refusing to fetch"):
        await _validate_public_host(blocked_url)


def test_parse_html_strips_boilerplate_and_extracts_sections() -> None:
    title, markdown, headings, blocks = parse_html_to_sections(
        SAMPLE_HTML,
        "https://example.com/mcp",
    )
    assert title == "Model Context Protocol Guide"
    assert "ignore-me" not in markdown
    assert "Accept cookies" not in markdown
    assert "Copyright 2026" not in markdown
    assert "Core Primitives" in headings
    assert len(blocks) >= 3
    assert any("open standard" in text for _, text in blocks)


def test_extract_sublinks_filters_same_domain_and_skip_paths() -> None:
    links = extract_sublinks(SAMPLE_HTML, "https://example.com/mcp", limit=3)
    assert links == ["https://example.com/docs/transport-security"]


def test_notebook_store_chunking_search_and_study_artifacts() -> None:
    store = NotebookStore(max_pages=2)
    page = store.ingest_html("https://example.com/mcp", SAMPLE_HTML)

    assert page.title == "Model Context Protocol Guide"
    assert page.chunk_ids
    assert "[1]" in page.tldr or any(f"[{cid}]" in page.tldr for cid in page.chunk_ids)
    assert page.concepts
    assert page.quiz

    hits = store.search_chunks("read-only context interactive HTML templates", top_k=3)
    assert hits
    top_chunk, top_score = hits[0]
    assert top_score > 0
    assert "Resources provide read-only context" in top_chunk.text

    # Re-ingesting the same URL replaces its prior snapshot cleanly.
    old_count = store.chunk_count
    store.ingest_html("https://example.com/mcp", SAMPLE_HTML)
    assert store.chunk_count == old_count
    assert len(store.list_pages()) == 1

    # Store remains bounded to max_pages.
    store.ingest_html("https://example.com/page-2", SAMPLE_HTML)
    store.ingest_html("https://example.com/page-3", SAMPLE_HTML)
    assert len(store.list_pages()) == 2
    assert store.get_page("https://example.com/mcp") is None
