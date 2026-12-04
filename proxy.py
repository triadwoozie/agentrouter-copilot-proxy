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
import sys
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
import time as _time
import asyncio as _asyncio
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

_resp_client = _httpx.AsyncClient(
    base_url="https://agentrouter.org/v1",
    timeout=_httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0),
    limits=_httpx.Limits(max_keepalive_connections=0),
)
_USAGE_FILE = _pathlib.Path.home() / ".copilot" / "ar_usage.json"
_REASONING_BY_TOOL_CALL_ID: dict[str, str] = {}


def _cache_tool_reasoning(tool_call_ids: set[str], reasoning_text: str) -> None:
    if not tool_call_ids:
        return
    for tc_id in tool_call_ids:
        _REASONING_BY_TOOL_CALL_ID[tc_id] = reasoning_text
    while len(_REASONING_BY_TOOL_CALL_ID) > 2000:
        _REASONING_BY_TOOL_CALL_ID.pop(next(iter(_REASONING_BY_TOOL_CALL_ID)))


def _record_chat_stream_event(
    model: str,
    ev: dict,
    reasoning_parts: list[str],
    tool_call_ids: set[str],
) -> None:
    usage = (ev.get("response") or {}).get("usage") or ev.get("usage")
    if usage:
        _record_usage(model, usage)
    choices = ev.get("choices")
    if not isinstance(choices, list):
        return
    updated = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        rc = delta.get("reasoning_content")
        if isinstance(rc, str) and rc:
            reasoning_parts.append(rc)
            updated = True
        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict):
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id:
                        tool_call_ids.add(tc_id)
                        updated = True
    if updated and tool_call_ids:
        _cache_tool_reasoning(tool_call_ids, "".join(reasoning_parts))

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
    if isinstance(node, dict) and isinstance(node.get("messages"), list):
        for msg in node["messages"]:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                if "reasoning_content" not in msg or msg["reasoning_content"] is None:
                    restored = ""
                    for tc in tcs:
                        if isinstance(tc, dict):
                            tc_id = tc.get("id")
                            if isinstance(tc_id, str) and tc_id in _REASONING_BY_TOOL_CALL_ID:
                                restored = _REASONING_BY_TOOL_CALL_ID[tc_id]
                                break
                    msg["reasoning_content"] = restored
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

def _normalize_chat_sse_event(event: bytes) -> bytes | None:
    lines = event.splitlines(keepends=True)
    data_indexes = [
        i for i, line in enumerate(lines)
        if line.rstrip(b"\r\n").startswith(b"data:")
    ]
    if not data_indexes:
        return event

    data = b"\n".join(
        lines[i].rstrip(b"\r\n").partition(b":")[2].lstrip()
        for i in data_indexes
    )
    if data == b"[DONE]":
        return event

    try:
        payload = _json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return event
    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list):
        return event

    reasoning_only = False
    for choice in payload["choices"]:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict) or "reasoning_content" not in delta:
            continue
        delta.pop("reasoning_content")
        if (
            not delta
            and choice.get("finish_reason") is None
            and choice.get("logprobs") is None
        ):
            reasoning_only = True

    if reasoning_only and all(
        not isinstance(choice, dict)
        or not isinstance(choice.get("delta"), dict)
        or (
            not choice["delta"]
            and choice.get("finish_reason") is None
            and choice.get("logprobs") is None
        )
        for choice in payload["choices"]
    ):
        return None

    normalized_data = b"data: " + _json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    output = []
    first_data = True
    for i, line in enumerate(lines):
        if i not in data_indexes:
            output.append(line)
        elif first_data:
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            output.append(normalized_data + ending)
            first_data = False
    return b"".join(output)

def _chat_sse_has_assistant_output(event: bytes) -> bool:
    for line in event.splitlines():
        if not line.startswith(b"data:"):
            continue
        try:
            payload = _json.loads(line.partition(b":")[2].lstrip())
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        choices = payload.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict) and (
                delta.get("content") or delta.get("tool_calls")
            ):
                return True
    return False

def _chat_sse_is_done(event: bytes) -> bool:
    return any(
        line.partition(b":")[2].strip() == b"[DONE]"
        for line in event.splitlines()
        if line.startswith(b"data:")
    )

def _chat_sse_error(event: bytes) -> object | None:
    for line in event.splitlines():
        if not line.startswith(b"data:"):
            continue
        try:
            payload = _json.loads(line.partition(b":")[2].lstrip())
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("error") is not None:
            return payload["error"]
    return None

def _chat_sse_shape(event: bytes) -> dict:
    for line in event.splitlines():
        if not line.startswith(b"data:"):
            continue
        try:
            payload = _json.loads(line.partition(b":")[2].lstrip())
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        choices = payload.get("choices")
        return {
            "keys": sorted(payload.keys()),
            "choices": [
                {
                    "delta_keys": sorted(choice.get("delta", {}).keys()),
                    "content_type": type(choice.get("delta", {}).get("content")).__name__,
                    "content_length": (
                        len(choice.get("delta", {}).get("content"))
                        if isinstance(choice.get("delta", {}).get("content"), str)
                        else None
                    ),
                    "finish_reason": choice.get("finish_reason"),
                }
                for choice in choices
                if isinstance(choice, dict) and isinstance(choice.get("delta"), dict)
            ] if isinstance(choices, list) else [],
        }
    return {"keys": []}

def _openai_error_response(status_code: int, body: bytes) -> _Response:
    body_text = body.decode("utf-8", "replace")
    print(
        f"[upstream {status_code}] {body_text}",
        file=sys.stderr,
        flush=True,
    )
    try:
        upstream_error = _json.loads(body)
    except (ValueError, UnicodeDecodeError):
        upstream_error = None

    error = upstream_error.get("error") if isinstance(upstream_error, dict) else None
    if isinstance(error, str):
        error = {"message": error}
    if not isinstance(error, dict):
        message = body_text or f"Upstream request failed with HTTP {status_code}"
        error = {"message": message}
    message = error.get("message")
    if not isinstance(message, str) or not message:
        message = body_text or f"Upstream request failed with HTTP {status_code}"
    error_type = error.get("type")
    if not isinstance(error_type, str) or not error_type:
        error_type = "upstream_error"
    code = error.get("code")
    if not isinstance(code, str):
        code = None
    param = error.get("param")
    if not isinstance(param, str) and param is not None:
        param = None
    return _JSONResponse(
        {
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
        status_code=status_code,
    )

def _openai_error_sse(message: str, error_type: str, code: str) -> bytes:
    error = {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }
    return b"data: " + _json.dumps(error).encode("utf-8") + b"\n\n"

def _chat_completion_json_to_sse(payload: dict, model: str) -> list[bytes]:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return [
            _openai_error_sse(
                "Upstream returned an invalid chat completion response.",
                "upstream_error",
                "invalid_upstream_response",
            ),
            b"data: [DONE]\n\n",
        ]

    base = {
        "id": payload.get("id") or "chatcmpl-proxy",
        "object": "chat.completion.chunk",
        "created": payload.get("created") or int(_time.time()),
        "model": payload.get("model") or model,
    }
    events = []
    for index, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") or choice.get("delta") or {}
        if not isinstance(message, dict):
            continue
        delta = {
            key: value for key, value in message.items()
            if key != "reasoning_content"
        }
        if not (delta.get("content") or delta.get("tool_calls")):
            continue
        events.append(
            {
                **base,
                "choices": [
                    {"index": choice.get("index", index), "delta": delta, "finish_reason": None}
                ],
            }
        )
        events.append(
            {
                **base,
                "choices": [
                    {
                        "index": choice.get("index", index),
                        "delta": {},
                        "finish_reason": choice.get("finish_reason") or "stop",
                    }
                ],
            }
        )

    if not events:
        return [
            _openai_error_sse(
                "Upstream completed without a content or tool-call delta.",
                "upstream_error",
                "empty_upstream_response",
            ),
            b"data: [DONE]\n\n",
        ]
    if payload.get("usage"):
        events.append({**base, "choices": [], "usage": payload["usage"]})
    return [
        b"data: "
        + _json.dumps(event, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        + b"\n\n"
        for event in events
    ] + [b"data: [DONE]\n\n"]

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
    stream_requested = False
    try:
        payload = _json.loads(raw_body)
        model = payload.get("model", model)
        stream_requested = bool(payload.get("stream"))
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

    resp = None
    byte_iter = None
    buf = b""
    event_lines = []
    has_assistant_output = False
    stream_had_error = False
    pending_chat_events = []
    observed_chat_shapes = []
    initial_chat_events = []
    stream_reasoning_parts = []
    stream_tool_call_ids = set()

    def process_event(event: bytes) -> list[bytes]:
        nonlocal has_assistant_output, stream_had_error
        if len(observed_chat_shapes) < 40:
            observed_chat_shapes.append(_chat_sse_shape(event))
        normalized = _normalize_chat_sse_event(event)
        if normalized is None:
            return []
        if _chat_sse_is_done(normalized):
            return []
        upstream_error = _chat_sse_error(normalized)
        if upstream_error is not None:
            stream_had_error = True
            print(
                f"[{endpoint}] upstream SSE error: "
                f"{_json.dumps(upstream_error, ensure_ascii=False)}",
                file=sys.stderr,
                flush=True,
            )
            return [normalized]
        if has_assistant_output:
            return [normalized]
        if _chat_sse_has_assistant_output(normalized):
            has_assistant_output = True
            ready = pending_chat_events + [normalized]
            pending_chat_events.clear()
            return ready
        pending_chat_events.append(normalized)
        return []

    max_attempts = 4
    for attempt in range(max_attempts):
        if attempt:
            await _asyncio.sleep(0.8 * (2 ** (attempt - 1)))
        buf = b""
        event_lines = []
        has_assistant_output = False
        stream_had_error = False
        pending_chat_events = []
        observed_chat_shapes = []
        initial_chat_events = []
        stream_reasoning_parts = []
        stream_tool_call_ids = set()

        req = _resp_client.build_request("POST", endpoint, headers=headers, content=raw_body)
        try:
            resp = await _resp_client.send(req, stream=True)
        except _httpx.TimeoutException as exc:
            if attempt < max_attempts - 1:
                print(
                    f"[{endpoint}] upstream timeout, retrying ({attempt + 1}/{max_attempts}): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            message = str(exc) or "The upstream request timed out"
            return _openai_error_response(
                504,
                _json.dumps(
                    {"error": {"message": message, "type": "upstream_timeout"}}
                ).encode("utf-8"),
            )
        except _httpx.HTTPError as exc:
            if attempt < max_attempts - 1:
                print(
                    f"[{endpoint}] upstream transport error, retrying ({attempt + 1}/{max_attempts}): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            message = str(exc) or "The upstream request could not be completed"
            return _openai_error_response(
                502,
                _json.dumps(
                    {"error": {"message": message, "type": "upstream_error"}}
                ).encode("utf-8"),
            )

        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
            err = await resp.aread()
            await resp.aclose()
            print(
                f"[{endpoint} {resp.status_code}] transient status, retrying ({attempt + 1}/{max_attempts}): "
                f"{err.decode('utf-8', 'ignore')[:200]}",
                file=sys.stderr,
                flush=True,
            )
            continue

        if resp.status_code >= 400:
            err = await resp.aread()
            await resp.aclose()
            return _openai_error_response(resp.status_code, err)

        if endpoint == "/chat/completions" and "text/event-stream" in resp.headers.get("content-type", ""):
            byte_iter = resp.aiter_bytes()
            pre_stream_err = None
            try:
                async for chunk in byte_iter:
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        event_lines.append(line + b"\n")
                        s = line.rstrip(b"\r")
                        if s.startswith(b"data: ") and s != b"data: [DONE]":
                            try:
                                ev = _json.loads(s[6:])
                                _record_chat_stream_event(
                                    model,
                                    ev,
                                    stream_reasoning_parts,
                                    stream_tool_call_ids,
                                )
                            except Exception:
                                pass
                        if not s:
                            event = b"".join(event_lines)
                            event_lines = []
                            emitted = process_event(event)
                            if emitted:
                                initial_chat_events.extend(emitted)
                    if has_assistant_output or stream_had_error:
                        break
                if not has_assistant_output and not stream_had_error:
                    if buf:
                        event_lines.append(buf)
                        buf = b""
                    if event_lines:
                        event = b"".join(event_lines)
                        event_lines = []
                        initial_chat_events.extend(process_event(event))
            except _httpx.HTTPError as exc:
                pre_stream_err = exc

            if pre_stream_err is not None:
                await resp.aclose()
                if attempt < max_attempts - 1:
                    print(
                        f"[{endpoint}] stream failed before first delta, retrying ({attempt + 1}/{max_attempts}): {pre_stream_err}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                if isinstance(pre_stream_err, _httpx.TimeoutException):
                    return _openai_error_response(
                        504,
                        _json.dumps({"error": {"message": str(pre_stream_err) or "The upstream stream timed out", "type": "upstream_timeout"}}).encode("utf-8"),
                    )
                return _openai_error_response(
                    502,
                    _json.dumps({"error": {"message": str(pre_stream_err) or "The upstream stream failed", "type": "upstream_error"}}).encode("utf-8"),
                )

            if not has_assistant_output and not stream_had_error:
                await resp.aclose()
                if attempt < max_attempts - 1:
                    print(
                        f"[{endpoint}] empty/reasoning-only SSE before first delta, retrying ({attempt + 1}/{max_attempts}); "
                        f"shapes={observed_chat_shapes}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                print(
                    f"[{endpoint}] upstream completed without a content or "
                    f"tool-call delta; event shapes={observed_chat_shapes}",
                    file=sys.stderr,
                    flush=True,
                )
                err_headers = {
                    k: v for k, v in resp.headers.items()
                    if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
                }

                async def _empty_err_sse():
                    yield _openai_error_sse(
                        "Upstream completed without a content or tool-call delta.",
                        "upstream_error",
                        "empty_upstream_response",
                    )
                    yield b"data: [DONE]\n\n"

                return _StreamingResponse(_empty_err_sse(), status_code=resp.status_code, headers=err_headers)
        break

    resp_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
    }

    if "text/event-stream" not in resp.headers.get("content-type", ""):
        raw = await resp.aread()
        await resp.aclose()
        try:
            completion = _json.loads(raw)
            usage = completion.get("usage")
            if usage:
                _record_usage(model, usage)
        except Exception:
            completion = None
        if endpoint == "/chat/completions" and stream_requested:
            if isinstance(completion, dict) and completion.get("error"):
                return _openai_error_response(
                    502,
                    _json.dumps(completion).encode("utf-8"),
                )
            events = _chat_completion_json_to_sse(
                completion if isinstance(completion, dict) else {},
                model,
            )

            async def _json_as_sse():
                for event in events:
                    yield event

            return _StreamingResponse(
                _json_as_sse(),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        return _Response(content=raw, status_code=resp.status_code, headers=resp_headers)

    async def _iter():
        nonlocal buf, event_lines
        if endpoint != "/chat/completions":
            local_buf = b""
            try:
                async for chunk in resp.aiter_bytes():
                    local_buf += chunk
                    while b"\n" in local_buf:
                        line, local_buf = local_buf.split(b"\n", 1)
                        s = line.strip()
                        if s.startswith(b"data: ") and s != b"data: [DONE]":
                            try:
                                ev = _json.loads(s[6:])
                                usage = (
                                    (ev.get("response") or {}).get("usage")
                                    or ev.get("usage")
                                )
                                if usage:
                                    _record_usage(model, usage)
                            except Exception:
                                pass
                    yield chunk
            finally:
                await resp.aclose()
            return

        stream_error = None
        try:
            for ev_bytes in initial_chat_events:
                yield ev_bytes
            if not stream_had_error and byte_iter is not None:
                async for chunk in byte_iter:
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        event_lines.append(line + b"\n")
                        s = line.rstrip(b"\r")
                        if s.startswith(b"data: ") and s != b"data: [DONE]":
                            try:
                                ev = _json.loads(s[6:])
                                _record_chat_stream_event(
                                    model,
                                    ev,
                                    stream_reasoning_parts,
                                    stream_tool_call_ids,
                                )
                            except Exception:
                                pass
                        if not s:
                            event = b"".join(event_lines)
                            event_lines = []
                            for normalized in process_event(event):
                                yield normalized
                if buf:
                    event_lines.append(buf)
                if event_lines:
                    event = b"".join(event_lines)
                    for normalized in process_event(event):
                        yield normalized
        except _httpx.HTTPError as exc:
            stream_error = exc
            print(
                f"[{endpoint}] upstream stream failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            await resp.aclose()
        if stream_error is not None:
            if isinstance(stream_error, _httpx.TimeoutException):
                yield _openai_error_sse(
                    str(stream_error) or "The upstream stream timed out",
                    "upstream_timeout",
                    "upstream_stream_timeout",
                )
            else:
                yield _openai_error_sse(
                    str(stream_error) or "The upstream stream failed",
                    "upstream_error",
                    "upstream_stream_error",
                )
        yield b"data: [DONE]\n\n"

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
