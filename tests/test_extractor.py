"""Offline unit tests for HTML extraction, SSRF checks, chunking, and search."""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator

import httpx
import pytest

import extractor
from extractor import (
    MAX_REDIRECTS,
    MAX_RESPONSE_BYTES,
    NotebookStore,
    _validate_public_host,
    extract_sublinks,
    fetch_html,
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
        "http://224.0.0.1/",
        "http://[ff02::1]/",
        "http://[4000::1]/",
    ],
)
async def test_validate_public_host_blocks_ssrf_targets(blocked_url: str) -> None:
    with pytest.raises(ValueError, match="Refusing to fetch"):
        await _validate_public_host(blocked_url)


@pytest.mark.asyncio
async def test_validate_public_host_blocks_dns_resolving_to_private_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_getaddrinfo(_host: str, _port: int, type: int = 0):
        return [(socket.AF_INET, type, 0, "", ("10.0.0.5", 80))]

    monkeypatch.setattr(extractor.socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ValueError, match="non-public IP address"):
        await _validate_public_host("https://evil.example.test/page")


class _FakeStreamResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
        encoding: str = "utf-8",
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks or []
        self.encoding = encoding

    @property
    def is_redirect(self) -> bool:
        return self.status_code in {301, 302, 303, 307, 308}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=None)  # type: ignore[arg-type]

    async def __aenter__(self) -> _FakeStreamResponse:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _make_fake_async_client(handler):
    class _FakeAsyncClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _FakeStreamResponse:
            return handler(method, url)

    return _FakeAsyncClient


@pytest.mark.asyncio
async def test_fetch_html_blocks_redirect_to_private_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_validate(url: str) -> None:
        if "127.0.0.1" in url:
            raise ValueError("Refusing to fetch non-public IP address: 127.0.0.1")

    def handler(_method: str, url: str) -> _FakeStreamResponse:
        return _FakeStreamResponse(
            status_code=302,
            headers={"location": "http://127.0.0.1/secret"},
        )

    monkeypatch.setattr(extractor, "_validate_public_host", fake_validate)
    monkeypatch.setattr(extractor.httpx, "AsyncClient", _make_fake_async_client(handler))
    with pytest.raises(ValueError, match="Refusing to fetch"):
        await fetch_html("https://public.example/start")


@pytest.mark.asyncio
async def test_fetch_html_enforces_max_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    async def allow_all(_url: str) -> None:
        return None

    def handler(_method: str, url: str) -> _FakeStreamResponse:
        return _FakeStreamResponse(status_code=302, headers={"location": url + "x"})

    monkeypatch.setattr(extractor, "_validate_public_host", allow_all)
    monkeypatch.setattr(extractor.httpx, "AsyncClient", _make_fake_async_client(handler))
    with pytest.raises(ValueError, match=f"maximum redirect limit \\({MAX_REDIRECTS}\\)"):
        await fetch_html("https://public.example/loop")


@pytest.mark.asyncio
async def test_fetch_html_rejects_disallowed_content_type(monkeypatch: pytest.MonkeyPatch) -> None:
    async def allow_all(_url: str) -> None:
        return None

    def handler(_method: str, _url: str) -> _FakeStreamResponse:
        return _FakeStreamResponse(
            status_code=200,
            headers={"content-type": "application/octet-stream"},
            chunks=[b"binary"],
        )

    monkeypatch.setattr(extractor, "_validate_public_host", allow_all)
    monkeypatch.setattr(extractor.httpx, "AsyncClient", _make_fake_async_client(handler))
    with pytest.raises(ValueError, match="Unsupported content type"):
        await fetch_html("https://public.example/file.bin")


@pytest.mark.asyncio
async def test_fetch_html_enforces_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def allow_all(_url: str) -> None:
        return None

    def handler(_method: str, _url: str) -> _FakeStreamResponse:
        return _FakeStreamResponse(
            status_code=200,
            headers={"content-type": "text/html"},
            chunks=[b"a" * (MAX_RESPONSE_BYTES + 1)],
        )

    monkeypatch.setattr(extractor, "_validate_public_host", allow_all)
    monkeypatch.setattr(extractor.httpx, "AsyncClient", _make_fake_async_client(handler))
    with pytest.raises(ValueError, match="exceeded the 2 MiB limit"):
        await fetch_html("https://public.example/huge")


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
