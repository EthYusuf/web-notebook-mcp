# DeepSeek + `web-notebook-mcp` Integration

Run **DeepSeek** models (via the OpenAI-compatible DeepSeek API at `https://api.deepseek.com`) directly against `web-notebook-mcp` for grounded webpage learning with inline `[n]` citations.

## Setup

```bash
pip install -e ".[deepseek]"
export DEEPSEEK_API_KEY="your-deepseek-api-key"
# Optional overrides
# export DEEPSEEK_BASE_URL="https://api.deepseek.com"
# export DEEPSEEK_MODEL="deepseek-chat"
```

## Usage (`stdio` — Zero Server Setup)

The client automatically spawns `server.py --transport stdio`, discovers `ingest_url`, `query_notebook`, and `render_study_widget`, and executes a bounded function-calling loop with strict `[n]` citation instructions:

```bash
python examples/deepseek_client/deepseek_notebook.py \
  --url https://docs.python.org/3/tutorial/introduction.html \
  --question "Which sequence types are introduced on this page?"
```

Pass `--crawl-sublinks` to also pull up to 3 same-domain internal pages.

## Usage (Streamable HTTP)

Start the MCP server first (`python server.py`), then connect over HTTP:

```bash
python examples/deepseek_client/deepseek_notebook.py \
  --server-url http://127.0.0.1:8000/mcp \
  --url https://en.wikipedia.org/wiki/Model_Context_Protocol \
  --question "What problem does MCP solve?"
```

## Why Use It with DeepSeek?

- **Token-efficient ingestion:** Strips scripts, styles, navbars, cookie banners, and ads before chunks reach DeepSeek's context window.
- **SSRF-safe fetching:** Rejects loopback, private, link-local, multicast, and reserved IPs across redirects and enforces a 2 MiB response cap.
- **Verifiable `[n]` citations:** Forces answers to cite numbered passages returned by `query_notebook`.
