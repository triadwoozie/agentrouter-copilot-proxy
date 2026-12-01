# AgentRouter Copilot & OpenCode Proxy

Local FastAPI proxy (`127.0.0.1:7187`) bridging **GitHub Copilot CLI** and **OpenCode** to AgentRouter's `/v1/responses`, `/v1/chat/completions`, and `/v1/messages` endpoints.

## What It Solves

- **Aliyun WAF & User-Agent Enforcement:** Rewrites `User-Agent` to `claude-cli/2.0.1 (external, cli)` and routes upstream traffic through Python `httpx` so Copilot CLI and OpenCode pass AgentRouter's auth and WAF TLS checks.
- **Dual-Endpoint Routing:**
  - `POST /v1/responses`: Native OpenAI Responses API passthrough for `gpt-6.2-sol`, `gpt-6.1-sol`, and `gpt-6-astra` (`"wireApi": "responses"`).
  - `POST /v1/chat/completions`: Chat Completions passthrough for `deepseek-v4.1-flash` with `stream_options.include_usage` injected automatically.
- **Latency Control (`reasoning.effort`):** Injects `"reasoning": {"effort": "medium"}` and `"max_output_tokens": 8192` on `gpt-6*` requests when unset so `gpt-6.2-sol` responds in seconds instead of stalling on `effort: max`.
- **Token & Spend Monitoring:** Parses streaming and non-streaming usage payloads (`input_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens`), logs cumulative USD spend to `~/.copilot/ar_usage.json`, and exposes `GET /usage`.

## Setup

```zsh
git clone [https://github.com/triadwoozie/agentrouter-copilot-proxy.git](https://github.com/triadwoozie/agentrouter-copilot-proxy.git) ~/agentrouter-opencode-proxy
cd ~/agentrouter-opencode-proxy
python3 -m venv .venv
.venv/bin/pip install fastapi uvicorn httpx anthropic
.venv/bin/uvicorn proxy:app --host 127.0.0.1 --port 7187
```

## GitHub Copilot CLI Configuration

### 1. `~/.copilot/providers.json`

Configure `agentrouter` (`"wireApi": "responses"`) for `gpt-6.2-sol` and `agentrouter-chat` (standard OpenAI Chat Completions) for `deepseek-v4.1-flash`:

```json
{
  "providers": [
    {
      "name": "agentrouter",
      "type": "openai",
      "wireApi": "responses",
      "baseUrl": "[http://127.0.0.1:7187/v1](http://127.0.0.1:7187/v1)",
      "apiKey": "YOUR_AGENTROUTER_API_KEY"
    },
    {
      "name": "agentrouter-chat",
      "type": "openai",
      "baseUrl": "[http://127.0.0.1:7187/v1](http://127.0.0.1:7187/v1)",
      "apiKey": "YOUR_AGENTROUTER_API_KEY"
    }
  ],
  "models": [
    {
      "id": "deepseek-v4.1-flash",
      "provider": "agentrouter-chat",
      "modelId": "deepseek-v4.1-flash"
    },
    {
      "id": "gpt-6.2-sol",
      "provider": "agentrouter",
      "modelId": "gpt-6.2-sol",
      "wireModel": "gpt-6.2-sol",
      "reasoning_effort": ["low", "medium", "high", "xhigh"]
    },
    {
      "id": "gpt-6-astra",
      "provider": "agentrouter",
      "modelId": "gpt-6-astra",
      "wireModel": "gpt-6-astra",
      "reasoning_effort": ["low", "medium", "high", "xhigh"]
    }
  ]
}
```

Switch models inside Copilot CLI with **`Ctrl + X` then `A`** (or `/model`).

### 2. Dedicated Escalation Subagent (`~/.copilot/agents/escalate.agent.md`)

Use `deepseek-v4.1-flash` for everyday turns and delegate complex debugging or merge conflicts to `gpt-6.2-sol` via `@escalate`:

```markdown
---
name: escalate
description: Deep reasoning escalation agent for complex bugs, tricky merge conflicts, and architectural decisions.
model: gpt-6.2-sol
---
You are an escalation specialist called only for difficult debugging, subtle logic/concurrency bugs, and complex architectural or merge-conflict resolution. Diagnose the root cause thoroughly and apply clean, minimal fixes.
```

### 3. Shell Auto-Start & Spend Monitor (`~/.zshrc`)

```zsh
ar-start() {
  if ! ss -tln | grep -q ':7187 '; then
    nohup ~/agentrouter-opencode-proxy/.venv/bin/uvicorn proxy:app       --app-dir ~/agentrouter-opencode-proxy --host 127.0.0.1 --port 7187       > /tmp/ar-proxy.log 2>&1 &
    sleep 0.6
  fi
}

ar-cost() {
  curl -s [http://127.0.0.1:7187/usage](http://127.0.0.1:7187/usage) || cat ~/.copilot/ar_usage.json 2>/dev/null
  echo ""
}

alias copilot='ar-start && command copilot'
```

- **Check cumulative spend & tokens:** `ar-cost`
- **Watch per-turn breakdown:** `tail -f /tmp/ar-proxy.log`
- **Reset local counter:** `rm -f ~/.copilot/ar_usage.json`

## OpenCode Configuration (`~/.config/opencode/opencode.json`)

```json
{
  "$schema": "[https://opencode.ai/config.json](https://opencode.ai/config.json)",
  "provider": {
    "agentrouter": {
      "name": "AgentRouter",
      "npm": "@ai-sdk/openai",
      "options": {
        "baseURL": "[http://127.0.0.1:7187/v1](http://127.0.0.1:7187/v1)",
        "apiKey": "YOUR_AGENTROUTER_API_KEY"
      },
      "models": {
        "gpt-6.2-sol": {
          "name": "GPT-6.2 Sol",
          "contextWindow": 200000,
          "maxTokens": 8192,
          "options": {
            "reasoningEffort": "medium"
          }
        }
      }
    }
  }
}
```
