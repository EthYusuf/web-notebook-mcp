# Using `web-notebook-mcp` with Claude Desktop & Claude Code

Because `widget.html` implements the **MCP Apps (SEP-1865)** JSON-RPC `postMessage` bridge in addition to the OpenAI Apps SDK bridge, and `server.py` supports both `stdio` and Streamable HTTP transports, you can run `web-notebook-mcp` directly with Claude.

## Option 1 — Claude Desktop (`stdio`)

1. Install dependencies in a virtual environment:

   ```bash
   python -m venv .venv
   # macOS / Linux
   .venv/bin/pip install -e .
   # Windows (PowerShell)
   .venv\Scripts\pip install -e .
   ```

2. Add the server to your `claude_desktop_config.json` (replace paths with your venv Python executable and repository location):

   - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
   - Windows: `%APPDATA%\Claude\claude_desktop_config.json`

   ```json
   {
     "mcpServers": {
       "web-notebook": {
         "command": "/absolute/path/to/web-notebook-mcp/.venv/bin/python",
         "args": [
           "/absolute/path/to/web-notebook-mcp/server.py",
           "--transport",
           "stdio"
         ]
       }
     }
   }
   ```

3. Restart Claude Desktop and try the `/study` (or `/ogren`) prompt or ask Claude to ingest a public URL with `ingest_url` and answer strictly using `[n]` citations via `query_notebook`.

## Option 2 — Claude Code (CLI)

Add the local server over `stdio`:

```bash
claude mcp add web-notebook -- /absolute/path/to/.venv/bin/python /absolute/path/to/server.py --transport stdio
```

Or connect to a running Streamable HTTP instance (`python server.py`):

```bash
claude mcp add --transport http web-notebook http://127.0.0.1:8000/mcp
```

## Notes

- Hosts supporting `text/html;profile=mcp-app` (MCP Apps / SEP-1865) render the interactive 3-tab study card (Executive Summary, Key Concepts, Interactive Self-Quiz) inline.
- Hosts without embedded HTML rendering still receive the full structured payload and grounded Markdown fallback text.
