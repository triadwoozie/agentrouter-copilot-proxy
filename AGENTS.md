# Repository Guidelines (`agentrouter-copilot-proxy`)

## Architecture & Entrypoint

- **`proxy.py`**: Single-file FastAPI application served via `uvicorn proxy:app --host 127.0.0.1 --port 7187`.
- **Routes**:
  - `POST /v1/responses`: Native OpenAI Responses API passthrough to `[https://agentrouter.org/v1/responses](https://agentrouter.org/v1/responses)` for `gpt-6*` models in GitHub Copilot CLI (`"wireApi": "responses"`) and OpenCode (`@ai-sdk/openai`).
  - `POST /v1/chat/completions`: OpenAI Chat Completions passthrough to `[https://agentrouter.org/v1/chat/completions](https://agentrouter.org/v1/chat/completions)` for `deepseek-v4.1-flash`.
  - `POST /v1/messages`: Upstream Anthropic Messages route inherited from `Goodnessmbakara/agentrouter-opencode-proxy`.
  - `GET /usage`: Returns cumulative token and USD spend metrics from `~/.copilot/ar_usage.json`.

## Critical Invariants

1. **Header Spoofing & TLS Client:** Keep `User-Agent: claude-cli/2.0.1 (external, cli)` and route upstream traffic through Python `httpx.AsyncClient` so AgentRouter's Aliyun WAF and auth checks pass.
2. **Reasoning Effort Default:** Keep the default `reasoning.effort` injection (`medium` or `low`) and `max_output_tokens` cap on `gpt-6*` models unless explicitly overridden; leaving `reasoning` unset causes `gpt-6.2-sol` to default to `max` effort and stall on large agent prompts.
3. **Zero-Mutation SSE Streaming:** When parsing usage events in `_iter()`, yield original raw chunks untouched so client SSE framing and tool-call deltas remain intact.
4. **No Secrets in Repo:** Never commit real API keys into `proxy.py`, `README.md`, or example configs; forward credentials dynamically from the incoming `Authorization` header.

## Verification

```zsh
.venv/bin/python -m py_compile proxy.py
curl -s [http://127.0.0.1:7187/usage](http://127.0.0.1:7187/usage)
```
