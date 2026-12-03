#!/usr/bin/env python3
"""
agentrouter-proxy: thin reverse-proxy for agentrouter.org.

AgentRouter's Aliyun WAF fingerprints TLS handshakes AND inspects
Anthropic SDK-specific headers (x-stainless-*, user-agent). Raw httpx
is blocked, and the AsyncAnthropic client is also rejected because its
asyncio SSL implementation produces a different TLS fingerprint.
Only requests made through the Python sync `anthropic` SDK pass the check.

This proxy keeps a single sync `anthropic.Anthropic` client (shared
connection pool, short keepalive_expiry to prevent zombie connections
when the upstream load balancer silently closes idle sockets).
Both the non-streaming and streaming paths offload to a thread via
asyncio.to_thread / a thread+queue so the FastAPI event loop stays free.

Usage:
    python proxy.py           # reads key from ~/.config/opencode/api_keys/AGENT_ROUTER_API_KEY
    AGENTROUTER_API_KEY=sk-... python proxy.py
"""
import asyncio
import json
import os
import queue
import threading
from pathlib import Path

import anthropic
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

# ── Config ────────────────────────────────────────────────────────────────────

TARGET   = "https://agentrouter.org"
PORT     = 7187
KEY_FILE = Path.home() / ".config/opencode/api_keys/AGENT_ROUTER_API_KEY"

# Seconds between received SSE chunks before aborting a streaming request.
CHUNK_TIMEOUT = 120

# agentrouter.org's load balancer drops idle connections after ~30 s.
# Setting keepalive_expiry below that threshold prevents our pool from
# trying to reuse a connection the server has already closed (zombie socket).
_HTTP_CLIENT = httpx.Client(
    limits=httpx.Limits(
        max_connections=50,
        max_keepalive_connections=5,
        keepalive_expiry=20.0,
    ),
    timeout=httpx.Timeout(connect=10, read=CHUNK_TIMEOUT, write=10, pool=5),
)


def _api_key() -> str:
    k = os.environ.get("AGENTROUTER_API_KEY", "").strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text().strip()
    if not k:
        raise RuntimeError(
            "No AGENTROUTER_API_KEY. "
            f"Set env var or create {KEY_FILE}"
        )
    return k


_anthropic_client: anthropic.Anthropic | None = None


def _client() -> anthropic.Anthropic:
    """Return the module-level sync client singleton (connection pool reused across requests)."""
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(
            api_key=_api_key(),
            base_url=TARGET,
            http_client=_HTTP_CLIENT,
        )
    return _anthropic_client


# ── Request translation ───────────────────────────────────────────────────────

_SKIP  = {"stream"}                     # handled separately
_STRIP = {"thinking", "output_config"}  # non-standard; trigger agentrouter content filter


def _kwargs(body: dict) -> dict:
    """Forward all fields except stream (handled separately) and non-standard extras."""
    return {k: v for k, v in body.items() if k not in _SKIP and k not in _STRIP}


# ── Streaming helper ──────────────────────────────────────────────────────────

def _stream_worker(kw: dict, q: queue.Queue) -> None:
    """
    Run inside a thread. Uses the sync Anthropic SDK's with_streaming_response
    to get raw SSE bytes and puts them into the queue, stripping any
    non-standard event types (e.g. billing_summary) that break OpenCode's parser.
    """
    SKIP_EVENTS: set[bytes] = {b"billing_summary"}

    try:
        with _client().messages.with_streaming_response.create(**kw) as resp:
            buf        = b""
            skip_block = False

            for raw_chunk in resp.iter_bytes(chunk_size=1024):
                buf += raw_chunk

                while True:
                    nl = buf.find(b"\n")
                    if nl == -1:
                        break
                    line     = buf[: nl + 1]   # include \n
                    buf      = buf[nl + 1:]
                    stripped = line.rstrip(b"\r\n")

                    if stripped.startswith(b"event:"):
                        event_name = stripped[6:].strip()
                        skip_block = event_name in SKIP_EVENTS
                        if skip_block:
                            continue
                    elif skip_block:
                        if stripped == b"":
                            skip_block = False  # blank line ends the event block
                        continue

                    q.put(line)

            if buf:
                q.put(buf)

    except Exception as exc:
        q.put(exc)
    finally:
        q.put(None)  # sentinel


async def _stream_gen(kw: dict):
    q: queue.Queue = queue.Queue()
    t = threading.Thread(target=_stream_worker, args=(kw, q), daemon=True)
    t.start()
    loop = asyncio.get_running_loop()
    while True:
        try:
            chunk = await asyncio.wait_for(
                loop.run_in_executor(None, q.get),
                timeout=CHUNK_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"No chunk received from agentrouter.org in {CHUNK_TIMEOUT}s — upstream stalled"
            )
        if chunk is None:
            break
        if isinstance(chunk, Exception):
            raise chunk
        yield chunk


# ── Routes ────────────────────────────────────────────────────────────────────

app = FastAPI()


@app.post("/v1/messages")
@app.post("/messages")
async def messages(request: Request):
    body = await request.json()
    kw   = _kwargs(body)

    if body.get("stream", False):
        kw["stream"] = True

        async def _safe_stream():
            try:
                async for chunk in _stream_gen(kw):
                    yield chunk
            except anthropic.APIStatusError as e:
                err = json.dumps({"type": "error", "error": {"type": "api_error", "message": str(e.body)}})
                yield f"event: error\ndata: {err}\n\n".encode()
            except Exception as e:
                err = json.dumps({"type": "error", "error": {"type": "api_error", "message": str(e)}})
                yield f"event: error\ndata: {err}\n\n".encode()

        return StreamingResponse(
            _safe_stream(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    # Non-streaming: sync SDK call in a thread to keep the event loop free
    def _run():
        return _client().messages.create(**kw)

    try:
        msg = await asyncio.to_thread(_run)
        return Response(content=msg.model_dump_json(), media_type="application/json")
    except anthropic.APIStatusError as e:
        return Response(
            content=json.dumps(e.body) if e.body else b"",
            status_code=e.status_code,
            media_type="application/json",
        )
    except Exception as e:
        return Response(
            content=json.dumps({"error": {"message": str(e), "type": "proxy_error"}}),
            status_code=500,
            media_type="application/json",
        )


@app.get("/v1/models")
@app.get("/models")
async def models():
    """Stub model list — only lists models confirmed working on agentrouter.org."""
    return {
        "object": "list",
        "data": [
            {"id": "claude-opus-4-6", "object": "model"},
        ],
    }


# ── Entry point (defined at bottom after all middleware/routes) ─────────────────

# --- Native /v1/responses passthrough for Copilot CLI ---
import gzip as _gzip
import zlib as _zlib
import json as _json
import pathlib as _pathlib
import httpx as _httpx
from fastapi import Request as _Request
from fastapi.responses import JSONResponse as _JSONResponse, Response as _Response, StreamingResponse as _StreamingResponse

try:
    import brotli as _brotli
    import zstandard as _zstandard
except ImportError as exc:
    raise RuntimeError(
        "Brotli and zstandard packages are required for request decompression"
    ) from exc

_resp_client = _httpx.AsyncClient(base_url="https://agentrouter.org/v1", timeout=300.0)
_USAGE_FILE = _pathlib.Path.home() / ".copilot" / "ar_usage.json"

_PRICING = {
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-6-astra": (10.00, 1.00, 50.00),
    "deepseek-v4.1-flash": (0.30, 0.006, 1.20),
    "deepseek-flash": (0.30, 0.006, 1.20),
}

def _calc_cost(model: str, inp: int, cached: int, out: int) -> float:
    r_in, r_cache, r_out = _PRICING.get(model, (2.00, 0.10, 10.00))
    if model.startswith("gpt-6") and inp > 272_000:
        r_in, r_cache, r_out = r_in * 2.0, r_cache * 2.0, r_out * 1.5
    fresh = max(0, inp - cached)
    return (fresh * r_in + cached * r_cache + out * r_out) / 1_000_000

def _record_usage(model: str, usage: dict):
    inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    in_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached = int(in_details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
    out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    out_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    reasoning = int(out_details.get("reasoning_tokens") or 0)
    cost = _calc_cost(model, inp, cached, out)

    data = {"total_usd": 0.0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "requests": 0}
    if _USAGE_FILE.exists():
        try:
            data.update(_json.loads(_USAGE_FILE.read_text()))
        except Exception:
            pass

    data["total_usd"] = round(data["total_usd"] + cost, 6)
    data["input_tokens"] += inp
    data["cached_tokens"] += cached
    data["output_tokens"] += out
    data["reasoning_tokens"] += reasoning
    data["requests"] += 1
    _USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _USAGE_FILE.write_text(_json.dumps(data, indent=2) + "\n")

    print(
        f"[{model}] in={inp:,} (cached={cached:,}) | out={out:,} (reasoning={reasoning:,}) "
        f"| turn=${cost:.4f} | total=${data['total_usd']:.4f}",
        flush=True,
    )

def _sanitize_schema(node):
    if isinstance(node, dict):
        if (node.get("type") == "object" or "required" in node) and not isinstance(node.get("required"), list):
            node["required"] = []
        if node.get("type") == "object" and node.get("properties") is None:
            node["properties"] = {}
        for v in list(node.values()):
            _sanitize_schema(v)
    elif isinstance(node, list):
        for item in node:
            _sanitize_schema(item)

def _decompress_body(raw_body: bytes, content_encoding: str) -> bytes:
    encodings = [encoding.strip().lower() for encoding in content_encoding.split(",")]
    encodings = [encoding for encoding in encodings if encoding and encoding != "identity"]
    for encoding in reversed(encodings):
        try:
            if encoding in ("gzip", "x-gzip"):
                raw_body = _gzip.decompress(raw_body)
            elif encoding == "deflate":
                try:
                    raw_body = _zlib.decompress(raw_body)
                except _zlib.error:
                    raw_body = _zlib.decompress(raw_body, -_zlib.MAX_WBITS)
            elif encoding == "br":
                raw_body = _brotli.decompress(raw_body)
            elif encoding == "zstd":
                decompressor = _zstandard.ZstdDecompressor().decompressobj()
                raw_body = decompressor.decompress(raw_body) + decompressor.flush()
            else:
                raise ValueError(f"Unsupported Content-Encoding: {encoding}")
        except Exception as exc:
            raise ValueError(f"Invalid {encoding} request body") from exc
    return raw_body

async def _forward_upstream(endpoint: str, request: _Request, inject_gpt6_defaults: bool):
    raw_body = await request.body()
    encoding = request.headers.get("content-encoding", "")
    try:
        raw_body = _decompress_body(raw_body, encoding)
    except ValueError as exc:
        return _JSONResponse(
            {"error": {"message": str(exc), "type": "invalid_request_error"}},
            status_code=400,
        )

    model = "gpt-6.2-sol"
    reencoded = False
    try:
        payload = _json.loads(raw_body)
        model = payload.get("model", model)
        _sanitize_schema(payload)
        if inject_gpt6_defaults and model.startswith("gpt-6"):
            if "reasoning" not in payload or not payload["reasoning"]:
                payload["reasoning"] = {"effort": "medium"}
            if "max_output_tokens" not in payload:
                payload["max_output_tokens"] = 8192
        elif endpoint == "/chat/completions" and payload.get("stream"):
            payload.setdefault("stream_options", {})["include_usage"] = True
        raw_body = _json.dumps(payload).encode("utf-8")
        reencoded = True
    except Exception as exc:
        print(f"[{endpoint}] JSON parse skipped ({type(exc).__name__}: {exc}, enc={encoding})", flush=True)

    skip_headers = {
        "host", "content-length", "transfer-encoding", "user-agent", "accept-encoding"
    }
    if reencoded or encoding.strip():
        skip_headers.add("content-encoding")

    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in skip_headers
    }
    headers["User-Agent"] = "claude-cli/2.0.1 (external, cli)"
    headers["Accept-Encoding"] = "identity"

    req = _resp_client.build_request("POST", endpoint, headers=headers, content=raw_body)
    resp = await _resp_client.send(req, stream=True)

    if resp.status_code >= 400:
        err = await resp.aread()
        await resp.aclose()
        try:
            _dbg = _json.loads(raw_body)
            _fn = next(
                (t.get("function", t) for t in _dbg.get("tools", [])
                 if (t.get("function") or t).get("name") == "fetch_copilot_cli_documentation"),
                None,
            )
            print(f"[DEBUG 400] path={request.url.path} enc={request.headers.get('content-encoding')} fn={_json.dumps(_fn)}", flush=True)
        except Exception as _e:
            print(f"[DEBUG 400] raw_len={len(raw_body)} err={_e}", flush=True)
        print(f"[{endpoint} {resp.status_code}] {err.decode('utf-8', 'ignore')[:500]}", flush=True)
        return _Response(content=err, status_code=resp.status_code, media_type=resp.headers.get("content-type", "application/json"))

    resp_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
    }

    if "text/event-stream" not in resp.headers.get("content-type", ""):
        raw = await resp.aread()
        await resp.aclose()
        try:
            usage = _json.loads(raw).get("usage")
            if usage:
                _record_usage(model, usage)
        except Exception:
            pass
        return _Response(content=raw, status_code=resp.status_code, headers=resp_headers)

    async def _iter():
        buf = b""
        try:
            async for chunk in resp.aiter_bytes():
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    s = line.strip()
                    if s.startswith(b"data: ") and s != b"data: [DONE]":
                        try:
                            ev = _json.loads(s[6:])
                            usage = (ev.get("response") or {}).get("usage") or ev.get("usage")
                            if usage:
                                _record_usage(model, usage)
                        except Exception:
                            pass
                yield chunk
        finally:
            await resp.aclose()

    return _StreamingResponse(_iter(), status_code=resp.status_code, headers=resp_headers)

# Middleware runs before any catch-all route in the inherited proxy.py
@app.middleware("http")
async def _copilot_intercept(request: _Request, call_next):
    path = request.url.path
    if request.method == "POST" and path in ("/v1/responses", "/responses"):
        return await _forward_upstream("/responses", request, inject_gpt6_defaults=True)
    if request.method == "POST" and path in ("/v1/chat/completions", "/chat/completions"):
        return await _forward_upstream("/chat/completions", request, inject_gpt6_defaults=False)
    if request.method == "GET" and path == "/usage":
        if not _USAGE_FILE.exists():
            return _JSONResponse({"total_usd": 0.0, "requests": 0})
        return _JSONResponse(_json.loads(_USAGE_FILE.read_text()))
    return await call_next(request)


if __name__ == "__main__":
    print(f"AgentRouter proxy  →  {TARGET}")
    print(f"Listening on http://127.0.0.1:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
