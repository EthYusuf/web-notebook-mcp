# web-notebook-mcp

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-ethyusuf-web-notebook-mcp-f9b75a90/badge.svg)](https://www.tensorblock.co/mcp/servers/github-ethyusuf-web-notebook-mcp-f9b75a90)

<p align="center">
  <img src="assets/logo.svg" alt="web-notebook-mcp logo" width="88" height="88" />
</p>

A minimal, production-grade **Model Context Protocol (MCP)** server that brings a NotebookLM-style grounded webpage learning and inline-citation workflow (`@study-url`, `/study`, and `/ogren`) to **ChatGPT**, **Claude**, **DeepSeek**, and **Hugging Face** workflows over **Streamable HTTP** (`/mcp`) or **`stdio`**.

## Why `web-notebook-mcp`?

- **Token-efficient extraction:** Strips `<script>`, `<style>`, navbars, cookie banners, sidebars, and ads with `BeautifulSoup`, returning clean Markdown and numbered chunks (`[1]`, `[2]`, …).
- **SSRF-hardened fetching:** Validates URL schemes, resolves DNS, blocks loopback / private / link-local / multicast / reserved IPs across redirects, and enforces a 2 MiB response limit.
- **Strictly grounded Q&A:** `query_notebook` ranks passages with lightweight IDF-weighted lexical retrieval and attaches strict inline-citation instructions so models answer strictly from ingested text.
- **Portable interactive Study Card (`widget.html`):** Self-contained single-file HTML/CSS/JS card (`ui://web-notebook/study-card.html`, MIME `text/html;profile=mcp-app`) with zero external CDNs, **Executive Summary**, **Key Concepts**, and **Interactive Self-Quiz** tabs plus clickable `[n]` citation drawers. Works on both **OpenAI Apps SDK (`window.openai`)** and **MCP Apps (`SEP-1865`)**.
- **Multi-ecosystem ready:** Includes working integrations for **ChatGPT Developer Mode**, **Claude Desktop / Claude Code**, **DeepSeek API**, and a **Hugging Face Open-Source AI Cookbook** notebook.

## Tools, Prompts & Resources

| Primitive | Name | Description |
|---|---|---|
| Tool | `ingest_url(url, crawl_sublinks=False)` | Fetch a public webpage (and optionally up to 3 same-domain internal links) and store numbered chunks. |
| Tool | `query_notebook(question)` | Retrieve top-6 IDF-ranked chunks with strict `[n]` citation grounding instructions. |
| Tool | `render_study_widget(url="")` | Serve the interactive 3-tab study card UI resource (`ui://web-notebook/study-card.html`). |
| Prompt | `/study` (alias: `/ogren`) | End-to-end study workflow: ingest URL → render study card → summarize with `[n]` citations. |
| Resource | `notebook://page/{page_id}` | Clean Markdown and numbered citations for any ingested URL (powers `@study-url` mentions). |
| Route | `GET /health` | Lightweight readiness probe returning server status, page count, and chunk count. |

## Architecture

```text
web-notebook-mcp/
├── server.py                               # MCPServer (MCP SDK v2), tools, prompts, resource, /health, HTTP & stdio
├── extractor.py                            # Async HTML fetcher, SSRF checks, boilerplate stripper, chunk store
├── widget.html                             # Self-contained 3-tab study card (zero external CDNs, Apps SDK + SEP-1865)
├── examples/
│   ├── claude_desktop/                     # Claude Desktop config & Claude Code CLI setup
│   ├── deepseek_client/                    # Real DeepSeek API (OpenAI-compatible) MCP tool-calling client (EN + CN)
│   └── huggingface_cookbook/               # Neutral open-source Jupyter notebook recipe
├── tests/                                  # Offline pytest suite (SSRF, extraction, server roundtrip, DeepSeek loop)
├── assets/logo.svg                         # Vector logo
├── server.json                             # Official MCP Registry manifest
├── pyproject.toml                          # Package metadata, optional extras, ruff & pytest config
├── requirements.txt                        # Core runtime dependencies
└── .github/workflows/ci.yml                # GitHub Actions CI (ruff + pytest + manifest/notebook validation)
```

> **Note on MCP SDK v2:** `mcp>=2.4` renamed `FastMCP` to `MCPServer` (`mcp.server.mcpserver.MCPServer`) and ships the MCP Apps extension in-core under `mcp.server.apps`. `openai-mcp-extensions>=0.3` targets this v2 `MCPServer` API directly.

## Local Setup

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e .
```

Run over **Streamable HTTP** (default, for ChatGPT Developer Mode & remote clients):

```bash
python server.py
# Endpoint: http://127.0.0.1:8000/mcp
# Health:   http://127.0.0.1:8000/health
```

Run over **`stdio`** (for Claude Desktop, Claude Code, DeepSeek client, and local MCP hosts):

```bash
python server.py --transport stdio
```

## Integrations

### 1. ChatGPT Developer Mode (OpenAI Apps SDK)

1. Expose your local HTTP server with a Cloudflare quick tunnel:

   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```

2. Open **Settings → Apps & Connectors → Advanced Settings** in ChatGPT on the web and enable **Developer Mode**.
3. Create a connector:
   - **Name:** `Web Notebook`
   - **Transport:** `Streamable HTTP`
   - **MCP Server URL:** `https://<your-tunnel>.trycloudflare.com/mcp`
   - **Authentication:** `No Auth` (local dev only)
4. Try `@study-url https://docs.python.org/3/tutorial/introduction.html` or `/study https://en.wikipedia.org/wiki/Model_Context_Protocol` (Turkish alias `/ogren` also works).

### 2. Claude Desktop & Claude Code (MCP Apps / SEP-1865)

See [`examples/claude_desktop/README.md`](examples/claude_desktop/README.md) for copy-paste `claude_desktop_config.json` and `claude mcp add` commands.

### 3. DeepSeek API (`https://api.deepseek.com`)

See [`examples/deepseek_client/README.md`](examples/deepseek_client/README.md) (中文: [`README_cn.md`](examples/deepseek_client/README_cn.md)):

```bash
pip install -e ".[deepseek]"
export DEEPSEEK_API_KEY="sk-..."
python examples/deepseek_client/deepseek_notebook.py \
  --url https://docs.python.org/3/tutorial/introduction.html \
  --question "Which sequence types are introduced?"
```

### 4. Hugging Face Open-Source Notebook

Open [`examples/huggingface_cookbook/grounded_web_learning_mcp.ipynb`](examples/huggingface_cookbook/grounded_web_learning_mcp.ipynb) for a self-contained walkthrough of boilerplate-free HTML extraction, numbered citation chunking, IDF retrieval, and connecting an open-source MCP server to Hugging Face Hub inference.

## Development & Tests

```bash
pip install -e ".[deepseek,dev]"
ruff check .
pytest
```

## Production Security

During local quick-tunnel testing, `MCP_ALLOWED_HOSTS` is unset so random `*.trycloudflare.com` `Host` headers are accepted. For production deployments behind a fixed hostname, set both environment variables to enable DNS rebinding protection:

```bash
MCP_ALLOWED_HOSTS=mcp.example.com
MCP_ALLOWED_ORIGINS=https://chatgpt.com
```

Note that `extractor.py` performs DNS validation before each request/redirect hop; if deploying into a high-trust multi-tenant environment, place outbound egress behind a proxy/firewall that blocks RFC 1918 and link-local ranges at the network layer to eliminate TOCTOU DNS rebinding windows.

## License

[MIT](LICENSE) © 2026 Yusuf (`EthYusuf`)
