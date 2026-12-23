# DeepSeek + `web-notebook-mcp` 集成指南

通过 DeepSeek 官方 OpenAI 兼容接口（`https://api.deepseek.com`）直接调用 `web-notebook-mcp` MCP 工具，实现带有精确 `[n]` 行内引用的网页学习与可溯源问答。

## 安装与配置

```bash
pip install -e ".[deepseek]"
export DEEPSEEK_API_KEY="your-deepseek-api-key"
# 可选环境变量
# export DEEPSEEK_BASE_URL="https://api.deepseek.com"
# export DEEPSEEK_MODEL="deepseek-chat"
```

## 使用方式（`stdio` 模式，无需额外启动服务）

客户端会自动以 `stdio` 方式启动 `server.py`，动态发现 `ingest_url`、`query_notebook` 和 `render_study_widget` 工具，并在受限循环中完成工具调用与引用回答：

```bash
python examples/deepseek_client/deepseek_notebook.py \
  --url https://docs.python.org/3/tutorial/introduction.html \
  --question "本页介绍了哪些内置序列类型？"
```

添加 `--crawl-sublinks` 可同时抓取同域名下最多 3 个相关子页面。

## 使用方式（Streamable HTTP 模式）

先启动 MCP 服务（`python server.py`），再通过 HTTP 连接：

```bash
python examples/deepseek_client/deepseek_notebook.py \
  --server-url http://127.0.0.1:8000/mcp \
  --url https://en.wikipedia.org/wiki/Model_Context_Protocol \
  --question "MCP 解决的核心问题是什么？"
```

## 核心优势

- **节省 Token：** 在内容进入 DeepSeek 上下文前自动移除脚本、样式、导航栏、广告与 Cookie 横幅。
- **SSRF 防护：** 校验 DNS 与重定向目标，拒绝回环、内网、链路本地与保留 IP，并限制单页最大 2 MiB。
- **精确引用：** 所有事实性陈述均绑定 `query_notebook` 返回的 `[1]`、`[2]` 段落编号，可验证溯源。
