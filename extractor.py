"""HTML fetching, boilerplate stripping, chunking, and grounded study extraction.

Zero heavy dependencies: uses ``httpx``, ``beautifulsoup4``, and the Python
standard library only. Designed for token-efficient ingestion with exact
numbered paragraph citations (``[1]``, ``[2]``, ...).
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import math
import re
import socket
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

USER_AGENT = (
    "Mozilla/5.0 (compatible; WebNotebookMCP/1.0; "
    "+https://github.com/EthYusuf/web-notebook-mcp)"
)
FETCH_TIMEOUT = httpx.Timeout(connect=8.0, read=12.0, write=8.0, pool=8.0)
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap per page
MAX_REDIRECTS = 5
MAX_SUBLINKS = 3
MAX_CHUNK_CHARS = 700
MAX_PAGES = 25
MAX_CHUNKS_PER_PAGE = 80

_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "object",
    "embed",
    "nav",
    "footer",
    "aside",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "dialog",
    "template",
)

_NOISE_PATTERN = re.compile(
    r"(?:^|[\s_-])("
    r"ad|ads|advert|banner|breadcrumb|cookie|consent|gdpr|modal|popup|"
    r"newsletter|signup|subscribe|social|share|sidebar|widget|promo|"
    r"related|comment|comments|footer|header|nav|navbar|menu|toc|skip-link"
    r")(?:$|[\s_-])",
    re.IGNORECASE,
)

_SKIP_LINK_PATTERN = re.compile(
    r"(\.(?:pdf|zip|gz|tar|png|jpe?g|gif|webp|svg|ico|css|js|json|xml|mp3|mp4|woff2?)$|"
    r"/(?:login|signin|sign-in|signup|sign-up|logout|register|cart|checkout|"
    r"privacy|terms|cookies|contact|about|legal|tag|tags|category|author|feed|rss)(?:/|$))",
    re.IGNORECASE,
)

_TOKEN_PATTERN = re.compile(r"[^\W_]{2,}", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"'(])")
_DEFINITION_PATTERN = re.compile(
    r"^([A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü0-9\s\-/()]{1,42}?)"
    r"\s+(?:is|are|refers to|means|represents|provides|allows|enables|uses|defines|"
    r"nedir|demektir|sağlar|kullanır|ifade eder|anlamına gelir)\s+(.{18,220})$"
)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "your",
        "can",
        "will",
        "into",
        "about",
        "more",
        "when",
        "what",
        "which",
        "how",
        "why",
        "who",
        "where",
        "their",
        "they",
        "them",
        "also",
        "than",
        "then",
        "some",
        "such",
        "only",
        "other",
        "over",
        "just",
        "like",
        "use",
        "used",
        "using",
        "all",
        "any",
        "each",
        "may",
        "its",
        "been",
        "being",
        "one",
        "two",
        "ve",
        "ile",
        "bir",
        "bu",
        "şu",
        "için",
        "olarak",
        "gibi",
        "daha",
        "çok",
        "olan",
        "veya",
        "hem",
        "kadar",
        "sonra",
        "önce",
        "nasıl",
        "neden",
        "hangi",
        "nedir",
        "var",
        "yok",
    }
)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A numbered passage extracted from an ingested webpage."""

    id: int
    url: str
    title: str
    section: str
    text: str

    def to_citation_dict(self, score: float | None = None) -> dict[str, Any]:
        """Serialize the chunk for tool responses and UI citation drawers."""
        data: dict[str, Any] = {
            "id": self.id,
            "citation": f"[{self.id}]",
            "url": self.url,
            "title": self.title,
            "section": self.section,
            "text": self.text,
        }
        if score is not None:
            data["score"] = round(score, 4)
        return data


@dataclass(slots=True)
class PageRecord:
    """Processed webpage stored in the session notebook."""

    page_id: str
    url: str
    title: str
    domain: str
    markdown: str
    word_count: int
    reading_minutes: int
    headings: list[str]
    chunk_ids: list[int]
    sublinks: list[str] = field(default_factory=list)
    tldr: str = ""
    highlights: list[dict[str, Any]] = field(default_factory=list)
    concepts: list[dict[str, Any]] = field(default_factory=list)
    quiz: list[dict[str, Any]] = field(default_factory=list)
    ingested_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


def normalize_url(raw_url: str) -> str:
    """Normalize and validate an HTTP(S) URL, stripping fragments."""
    cleaned, _ = urldefrag(raw_url.strip())
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Only valid http:// and https:// URLs are supported.")
    path = parsed.path or "/"
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        path=path,
    )
    return normalized.geturl()


def _page_id_for(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


def _tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in (m.group(0).lower() for m in _TOKEN_PATTERN.finditer(text))
        if tok not in _STOPWORDS
    ]


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_public_ip(ip_text: str) -> bool:
    addr = ipaddress.ip_address(ip_text)
    return (
        addr.is_global
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_unspecified
    )


async def _validate_public_host(url: str) -> None:
    """Reject loopback, private, link-local, multicast, and reserved targets."""
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise ValueError("URL must include a hostname.")
    if host.lower() in {"localhost", "localhost.localdomain"}:
        raise ValueError("Refusing to fetch localhost URLs.")

    try:
        # Handle IP literals directly without DNS lookup.
        if not _is_public_ip(host):
            raise ValueError(f"Refusing to fetch non-public IP address: {host}")
        return
    except ValueError as exc:
        if "Refusing to fetch" in str(exc):
            raise

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo,
            host,
            port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{host}': {exc}") from exc

    if not infos:
        raise ValueError(f"No DNS records found for hostname '{host}'.")

    for info in infos:
        ip_str = info[4][0]
        if not _is_public_ip(ip_str):
            raise ValueError(
                f"Hostname '{host}' resolved to a non-public IP address."
            )


async def fetch_html(url: str) -> tuple[str, str]:
    """Fetch an HTML or plain-text webpage safely with manual redirect checks.

    Returns:
        A ``(final_url, body_text)`` tuple.
    """
    current_url = normalize_url(url)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        "Accept-Language": "en-US,en;q=0.9,tr;q=0.8",
    }

    async with httpx.AsyncClient(
        timeout=FETCH_TIMEOUT,
        follow_redirects=False,
        headers=headers,
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            await _validate_public_host(current_url)
            async with client.stream("GET", current_url) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Redirect response missing Location header.")
                    current_url = normalize_url(urljoin(current_url, location))
                    continue

                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if (
                    content_type
                    and "text/html" not in content_type
                    and "application/xhtml+xml" not in content_type
                    and "text/plain" not in content_type
                ):
                    raise ValueError(
                        f"Unsupported content type '{content_type}'. Expected HTML or text."
                    )

                chunks: list[bytes] = []
                total = 0
                async for part in response.aiter_bytes():
                    total += len(part)
                    if total > MAX_RESPONSE_BYTES:
                        raise ValueError(
                            f"Page exceeded the {MAX_RESPONSE_BYTES // (1024 * 1024)} MiB limit."
                        )
                    chunks.append(part)

                encoding = response.encoding or "utf-8"
                body = b"".join(chunks).decode(encoding, errors="replace")
                return current_url, body

    raise ValueError(f"Exceeded maximum redirect limit ({MAX_REDIRECTS}).")


def _looks_like_noise(tag: Tag) -> bool:
    """Heuristically identify ad, cookie, sidebar, and chrome containers."""
    if tag.name in {"html", "body", "main", "article"}:
        return False
    if tag.has_attr("hidden") or tag.get("aria-hidden") == "true":
        return True
    style = str(tag.get("style", "")).replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    attrs = [str(tag.get("id", ""))]
    raw_class = tag.get("class")
    if isinstance(raw_class, list):
        attrs.extend(str(item) for item in raw_class)
    elif raw_class:
        attrs.append(str(raw_class))
    combined = " ".join(attrs)
    return bool(combined and _NOISE_PATTERN.search(combined))


def _strip_boilerplate(soup: BeautifulSoup) -> Tag:
    """Remove non-content elements and return the highest-signal root node."""
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    for tag in list(soup.find_all(True)):
        if tag.parent is not None and _looks_like_noise(tag):
            tag.decompose()

    # Keep top-level content inside main/article when available.
    for selector in ("article", "main", "[role='main']"):
        candidate = soup.select_one(selector)
        if candidate is not None and len(_clean_text(candidate.get_text(" "))) >= 180:
            return candidate

    return soup.body or soup


def extract_sublinks(html: str, base_url: str, limit: int = MAX_SUBLINKS) -> list[str]:
    """Extract up to ``limit`` high-signal internal links from the same domain."""
    soup = BeautifulSoup(html, "html.parser")
    base_parsed = urlparse(base_url)
    base_host = base_parsed.netloc.lower()

    for tag in soup.find_all(["nav", "footer", "aside"]):
        tag.decompose()

    root: Tag = soup.select_one("article, main, [role='main']") or soup.body or soup
    seen: set[str] = {base_url}
    candidates: list[tuple[int, str]] = []

    for anchor in root.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
            continue
        try:
            full_url = normalize_url(urljoin(base_url, href))
        except ValueError:
            continue

        parsed = urlparse(full_url)
        if parsed.netloc.lower() != base_host or full_url in seen:
            continue
        if _SKIP_LINK_PATTERN.search(parsed.path):
            continue

        label = _clean_text(anchor.get_text(" "))
        if len(label) < 4:
            continue

        # Favor links with descriptive anchor text and deeper article/doc paths.
        depth = len([seg for seg in parsed.path.split("/") if seg])
        score = min(len(label), 60) + depth * 8
        seen.add(full_url)
        candidates.append((score, full_url))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [url for _, url in candidates[:limit]]


def _split_long_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = _SENTENCE_SPLIT.split(text)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            parts.append(current)
        if len(sentence) > limit:
            parts.extend(
                sentence[idx : idx + limit].strip()
                for idx in range(0, len(sentence), limit)
            )
            current = ""
        else:
            current = sentence
    if current:
        parts.append(current)
    return parts


def parse_html_to_sections(
    html: str,
    url: str,
) -> tuple[str, str, list[str], list[tuple[str, str]]]:
    """Convert raw HTML into clean title, Markdown, headings, and chunkable blocks.

    Returns:
        ``(title, markdown, headings, section_blocks)`` where each block is a
        ``(section_heading, text)`` pair ready for numbered citation chunking.
    """
    soup = BeautifulSoup(html, "html.parser")
    raw_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if not raw_title and isinstance(og_title, Tag) and og_title.get("content"):
        raw_title = str(og_title["content"]).strip()

    root = _strip_boilerplate(soup)
    h1 = root.find("h1")
    title = _clean_text(raw_title or (h1.get_text(" ") if h1 else urlparse(url).netloc))

    markdown_lines: list[str] = [f"# {title}"]
    headings: list[str] = []
    blocks: list[tuple[str, str]] = []
    seen_texts: set[str] = set()
    current_section = "Overview"

    for elem in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote"]):
        # Skip nested list items/paragraphs already captured by a parent pre/blockquote.
        if elem.find_parent(["pre", "blockquote"]) is not None and elem.name not in {
            "pre",
            "blockquote",
        }:
            continue
        if elem.name == "li":
            text = _clean_text(elem.get_text(" "))
            if len(text) < 20:
                continue
            key = text.lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            markdown_lines.append(f"- {text}")
            for part in _split_long_text(text):
                blocks.append((current_section, part))
        elif elem.name in {"h1", "h2", "h3", "h4"}:
            heading = _clean_text(elem.get_text(" "))
            if not heading or len(heading) > 140:
                continue
            current_section = heading
            if heading != title and heading not in headings:
                headings.append(heading)
            level = int(elem.name[1])
            markdown_lines.append(f"\n{'#' * min(level + 1, 4)} {heading}")
        elif elem.name == "pre":
            code = elem.get_text("\n").strip()
            if len(code) < 12 or len(code) > 1200:
                continue
            key = code.lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            markdown_lines.append(f"```\n{code}\n```")
            blocks.append((current_section, code))
        else:
            text = _clean_text(elem.get_text(" "))
            if len(text) < 35:
                continue
            key = text.lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            prefix = "> " if elem.name == "blockquote" else ""
            markdown_lines.append(f"{prefix}{text}")
            for part in _split_long_text(text):
                blocks.append((current_section, part))

    # Fallback for text-only or minimally structured pages (e.g., plain text).
    if not blocks:
        fallback = _clean_text(root.get_text(" "))
        if fallback:
            for part in _split_long_text(fallback):
                blocks.append((current_section, part))
                markdown_lines.append(part)

    markdown = "\n\n".join(line.strip() for line in markdown_lines if line.strip())
    return title, markdown, headings[:12], blocks[:MAX_CHUNKS_PER_PAGE]


def _extract_sentences_with_chunks(chunks: list[Chunk]) -> list[tuple[str, Chunk]]:
    pairs: list[tuple[str, Chunk]] = []
    for chunk in chunks:
        if "\n" in chunk.text and len(chunk.text.splitlines()) > 3:
            continue  # Skip code blocks for prose summaries and quiz stems.
        for sentence in _SENTENCE_SPLIT.split(chunk.text):
            cleaned = _clean_text(sentence)
            if 40 <= len(cleaned) <= 240:
                pairs.append((cleaned, chunk))
    return pairs


def _build_study_artifacts(
    title: str,
    headings: list[str],
    chunks: list[Chunk],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive grounded summary, key concepts, and self-quiz from parsed chunks."""
    if not chunks:
        return (
            f"No extractable text found for {title}.",
            [],
            [],
            [],
        )

    all_tokens = [tok for chunk in chunks for tok in _tokenize(chunk.text)]
    freq = Counter(all_tokens)
    sentence_pairs = _extract_sentences_with_chunks(chunks)

    # 1. Executive summary & highlights scored by informative keyword density.
    scored_sentences: list[tuple[float, str, Chunk]] = []
    seen_sents: set[str] = set()
    for idx, (sentence, chunk) in enumerate(sentence_pairs):
        norm = sentence.lower()
        if norm in seen_sents:
            continue
        seen_sents.add(norm)
        tokens = set(_tokenize(sentence))
        if not tokens:
            continue
        density = sum(freq[t] for t in tokens) / math.sqrt(len(tokens) + 1)
        position_bonus = 1.25 if idx < 3 else 1.0
        scored_sentences.append((density * position_bonus, sentence, chunk))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_highlights = scored_sentences[:4]

    if top_highlights:
        tldr = f"{top_highlights[0][1]} [{top_highlights[0][2].id}]"
        if len(top_highlights) > 1:
            tldr = f"{tldr} {top_highlights[1][1]} [{top_highlights[1][2].id}]"
    else:
        first_chunk = chunks[0]
        snippet = first_chunk.text[:220].rstrip()
        tldr = f"{snippet} [{first_chunk.id}]"

    highlights = [
        {
            "text": sentence,
            "citation": f"[{chunk.id}]",
            "chunkId": chunk.id,
            "section": chunk.section,
        }
        for _, sentence, chunk in top_highlights
    ]

    # 2. Key concepts: prefer explicit definitions, then headings + top terms.
    concepts: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    used_concept_sents: set[str] = set()

    for sentence, chunk in sentence_pairs:
        match = _DEFINITION_PATTERN.match(sentence)
        if match:
            term = _clean_text(match.group(1)).rstrip(":-–")
            if term.lower() in seen_terms or len(term) < 3:
                continue
            seen_terms.add(term.lower())
            used_concept_sents.add(sentence.lower())
            concepts.append(
                {
                    "term": term,
                    "definition": sentence,
                    "section": chunk.section,
                    "citation": f"[{chunk.id}]",
                    "chunkId": chunk.id,
                }
            )
        if len(concepts) >= 6:
            break

    if len(concepts) < 5:
        for heading in headings:
            if heading.lower() in seen_terms:
                continue
            matching = next(
                (
                    chunk
                    for chunk in chunks
                    if chunk.section == heading
                    and chunk.text.lower() not in used_concept_sents
                ),
                None,
            )
            if matching is None:
                continue
            seen_terms.add(heading.lower())
            used_concept_sents.add(matching.text.lower())
            preview = matching.text[:200].rstrip()
            if len(matching.text) > 200:
                preview += "..."
            concepts.append(
                {
                    "term": heading,
                    "definition": preview,
                    "section": heading,
                    "citation": f"[{matching.id}]",
                    "chunkId": matching.id,
                }
            )
            if len(concepts) >= 6:
                break

    if len(concepts) < 4:
        for term, _count in freq.most_common(20):
            if term in seen_terms or len(term) < 4:
                continue
            matching = next(
                (
                    (sent, chunk)
                    for sent, chunk in sentence_pairs
                    if sent.lower() not in used_concept_sents
                    and re.search(rf"(?<!-)\b{re.escape(term)}\b(?!-)", sent, re.IGNORECASE)
                ),
                None,
            )
            if matching is None:
                continue
            sent, chunk = matching
            seen_terms.add(term)
            used_concept_sents.add(sent.lower())
            concepts.append(
                {
                    "term": term.title(),
                    "definition": sent,
                    "section": chunk.section,
                    "citation": f"[{chunk.id}]",
                    "chunkId": chunk.id,
                }
            )
            if len(concepts) >= 6:
                break

    # 3. Interactive self-quiz grounded strictly in extracted sentences & terms.
    quiz: list[dict[str, Any]] = []
    vocab_pool = [term for term, _ in freq.most_common(28) if len(term) >= 4]
    used_quiz_sents: set[str] = set()
    used_answers: set[str] = set()

    for _, sentence, chunk in scored_sentences:
        if len(quiz) >= 4:
            break
        if sentence in used_quiz_sents:
            continue
        candidates = [
            word
            for word in vocab_pool
            if word.lower() not in used_answers
            and re.search(
                rf"(?<!-)\b{re.escape(word)}\b(?!-)",
                sentence,
                re.IGNORECASE,
            )
        ]
        if not candidates:
            continue
        answer_word = candidates[0]
        match = re.search(
            rf"(?<!-)\b({re.escape(answer_word)})\b(?!-)",
            sentence,
            re.IGNORECASE,
        )
        if not match:
            continue
        display_answer = match.group(1)
        distractors = [
            w.title() if display_answer[0].isupper() else w
            for w in vocab_pool
            if w.lower() != answer_word.lower()
        ][:3]
        if len(distractors) < 3:
            continue

        blanked = (
            sentence[: match.start()] + "______" + sentence[match.end() :]
        )
        # Deterministic rotation avoids always placing the correct answer first.
        correct_index = len(quiz) % 4
        options = distractors.copy()
        options.insert(correct_index, display_answer)
        used_quiz_sents.add(sentence)
        used_answers.add(answer_word.lower())
        quiz.append(
            {
                "id": f"q{len(quiz) + 1}",
                "question": f"Fill in the blank based on the source: {blanked}",
                "options": options,
                "correctIndex": correct_index,
                "explanation": f"Directly stated in {chunk.section}: \"{sentence}\"",
                "citation": f"[{chunk.id}]",
                "chunkId": chunk.id,
            }
        )

    # Guarantee at least one grounding question even for very short pages.
    if not quiz and chunks:
        chunk = chunks[0]
        options = [
            chunk.section,
            "Pricing & Billing FAQ",
            "Server Release Changelog",
            "Legacy Browser Polyfills",
        ]
        quiz.append(
            {
                "id": "q1",
                "question": f"Which section does the following excerpt belong to? \"{chunk.text[:120]}...\"",
                "options": options,
                "correctIndex": 0,
                "explanation": f"This excerpt was extracted from the '{chunk.section}' section.",
                "citation": f"[{chunk.id}]",
                "chunkId": chunk.id,
            }
        )

    return tldr, highlights, concepts, quiz


class NotebookStore:
    """Bounded in-memory notebook storing numbered chunks per session."""

    def __init__(self, max_pages: int = MAX_PAGES) -> None:
        self._max_pages = max_pages
        self._next_chunk_id = 1
        self._pages: OrderedDict[str, PageRecord] = OrderedDict()
        self._chunks: dict[int, Chunk] = {}

    def ingest_html(
        self,
        url: str,
        html: str,
        sublinks: list[str] | None = None,
    ) -> PageRecord:
        """Parse HTML, replace any prior snapshot of ``url``, and store chunks."""
        normalized = normalize_url(url)
        if normalized in self._pages:
            self._remove_page(normalized)

        while len(self._pages) >= self._max_pages:
            oldest_url, _ = self._pages.popitem(last=False)
            self._remove_page(oldest_url)

        title, markdown, headings, blocks = parse_html_to_sections(html, normalized)
        page_chunks: list[Chunk] = []
        chunk_ids: list[int] = []

        for section, text in blocks:
            cid = self._next_chunk_id
            self._next_chunk_id += 1
            chunk = Chunk(
                id=cid,
                url=normalized,
                title=title,
                section=section,
                text=text,
            )
            self._chunks[cid] = chunk
            page_chunks.append(chunk)
            chunk_ids.append(cid)

        word_count = len(markdown.split())
        reading_minutes = max(1, round(word_count / 220))
        tldr, highlights, concepts, quiz = _build_study_artifacts(
            title,
            headings,
            page_chunks,
        )

        record = PageRecord(
            page_id=_page_id_for(normalized),
            url=normalized,
            title=title,
            domain=urlparse(normalized).netloc,
            markdown=markdown,
            word_count=word_count,
            reading_minutes=reading_minutes,
            headings=headings,
            chunk_ids=chunk_ids,
            sublinks=sublinks or [],
            tldr=tldr,
            highlights=highlights,
            concepts=concepts,
            quiz=quiz,
        )
        self._pages[normalized] = record
        self._pages.move_to_end(normalized)
        return record

    def _remove_page(self, url: str) -> None:
        record = self._pages.pop(url, None)
        if record is None:
            return
        for cid in record.chunk_ids:
            self._chunks.pop(cid, None)

    def get_page(self, url: str) -> PageRecord | None:
        """Retrieve a page record by URL (exact normalized match)."""
        try:
            normalized = normalize_url(url)
        except ValueError:
            return None
        return self._pages.get(normalized)

    def get_page_by_id(self, page_id: str) -> PageRecord | None:
        """Retrieve a page record by its short deterministic page ID."""
        for page in self._pages.values():
            if page.page_id == page_id:
                return page
        return None

    def get_latest_page(self) -> PageRecord | None:
        """Return the most recently ingested page, if any."""
        if not self._pages:
            return None
        return next(reversed(self._pages.values()))

    def list_pages(self) -> list[PageRecord]:
        """Return all ingested pages ordered most-recent first."""
        return list(reversed(self._pages.values()))

    def get_chunks(self, chunk_ids: list[int]) -> list[Chunk]:
        """Return existing chunks matching ``chunk_ids`` in order."""
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def search_chunks(
        self,
        question: str,
        top_k: int = 6,
    ) -> list[tuple[Chunk, float]]:
        """Rank chunks using lightweight IDF-weighted lexical overlap."""
        chunks = list(self._chunks.values())
        if not chunks:
            return []

        q_tokens = _tokenize(question)
        q_lower = question.strip().lower()
        if not q_tokens:
            return [(chunk, 0.1) for chunk in chunks[:top_k]]

        doc_count = len(chunks)
        df: Counter[str] = Counter()
        chunk_tokens: list[Counter[str]] = []
        for chunk in chunks:
            counts = Counter(
                _tokenize(f"{chunk.title} {chunk.section} {chunk.text}")
            )
            chunk_tokens.append(counts)
            for token in set(q_tokens):
                if counts.get(token, 0) > 0:
                    df[token] += 1

        scored: list[tuple[Chunk, float]] = []
        for chunk, counts in zip(chunks, chunk_tokens, strict=True):
            score = 0.0
            for token in set(q_tokens):
                tf = counts.get(token, 0)
                if tf > 0:
                    idf = math.log(1.0 + (doc_count + 1) / (df[token] + 1))
                    score += (1.0 + math.log(tf)) * idf
            if q_lower and len(q_lower) >= 4 and q_lower in chunk.text.lower():
                score += 3.0
            title_section = f"{chunk.title} {chunk.section}".lower()
            if any(tok in title_section for tok in q_tokens):
                score += 0.6
            if score > 0:
                scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        if not scored:
            # Return introductory context so the model can confirm absence accurately.
            return [(chunk, 0.0) for chunk in chunks[: min(3, top_k)]]
        return scored[:top_k]
