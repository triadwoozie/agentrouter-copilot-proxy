import contextlib
import gzip
import io
import unittest
import zlib
from unittest.mock import patch

import brotli
import proxy
import zstandard


class SchemaSanitizationTests(unittest.TestCase):
    def test_normalizes_invalid_required_recursively(self):
        schema = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "fetch_copilot_cli_documentation",
                        "parameters": {
                            "type": "object",
                            "required": None,
                            "properties": {
                                "filter": {
                                    "type": "object",
                                    "required": None,
                                    "properties": {"term": {"type": "string"}},
                                }
                            },
                        },
                    },
                }
            ]
        }

        proxy._sanitize_schema(schema)

        parameters = schema["tools"][0]["function"]["parameters"]
        self.assertEqual(parameters["required"], [])
        self.assertEqual(parameters["properties"]["filter"]["required"], [])

    def test_preserves_valid_required_lists(self):
        schema = {"type": "object", "required": ["query"], "properties": {}}

        proxy._sanitize_schema(schema)

        self.assertEqual(schema["required"], ["query"])

    def test_chat_sse_normalization_removes_reasoning_only_deltas(self):
        event = (
            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"private"}'
            b',"finish_reason":null}]}\n\n'
        )

        self.assertIsNone(proxy._normalize_chat_sse_event(event))

    def test_chat_sse_normalization_preserves_content_and_tool_calls(self):
        event = (
            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"private",'
            b'"content":"answer","tool_calls":[{"index":0,"id":"call_1",'
            b'"type":"function","function":{"name":"lookup","arguments":"{}"}}]},'
            b'"finish_reason":null}]}\n\n'
        )

        normalized = proxy._normalize_chat_sse_event(event)
        payload = proxy._json.loads(normalized.splitlines()[0][6:])
        delta = payload["choices"][0]["delta"]

        self.assertEqual(delta["content"], "answer")
        self.assertEqual(delta["tool_calls"][0]["function"]["name"], "lookup")
        self.assertNotIn("reasoning_content", delta)

    def test_chat_client_has_explicit_long_read_timeout(self):
        timeout = proxy._resp_client.timeout

        self.assertEqual(timeout.connect, 15.0)
        self.assertEqual(timeout.read, 300.0)
        self.assertEqual(timeout.write, 30.0)
        self.assertEqual(timeout.pool, 15.0)

    def test_upstream_errors_are_logged_and_return_openai_error_json(self):
        upstream_body = b'{"error":{"message":"No available channel","type":"server_error"}}'
        stderr = io.StringIO()

        with contextlib.redirect_stderr(stderr):
            response = proxy._openai_error_response(503, upstream_body)

        error = proxy._json.loads(response.body)["error"]
        self.assertEqual(response.status_code, 503)
        self.assertEqual(error["message"], "No available channel")
        self.assertIn("[upstream 503]", stderr.getvalue())
        self.assertIn("No available channel", stderr.getvalue())

    def test_json_chat_completion_becomes_sse_without_reasoning_content(self):
        events = proxy._chat_completion_json_to_sse(
            {
                "id": "chatcmpl_test",
                "model": "deepseek-v4.1-flash",
                "choices": [{
                    "index": 0,
                    "message": {
                        "reasoning_content": "private",
                        "content": "Ready.",
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup_weather", "arguments": "{}"},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
            "deepseek-v4.1-flash",
        )
        chunks = [
            proxy._json.loads(line[6:])
            for event in events
            for line in event.splitlines()
            if line.startswith(b"data: {")
        ]
        delta = chunks[0]["choices"][0]["delta"]

        self.assertEqual(delta["content"], "Ready.")
        self.assertEqual(delta["tool_calls"][0]["function"]["name"], "lookup_weather")
        self.assertNotIn("reasoning_content", delta)
        self.assertEqual(events[-1], b"data: [DONE]\n\n")


class CompressedSchemaForwardingTests(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_chat_preserves_content_and_tool_call_deltas(self):
        body = proxy._json.dumps(
            {"model": "deepseek-v4.1-flash", "stream": True}
        ).encode()
        upstream_events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "private"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "Ready.", "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup_weather", "arguments": "{}"}}], "reasoning_content": "private"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
        stream_body = b"".join(
            b"data: " + proxy._json.dumps(event).encode() + b"\n\n"
            for event in upstream_events
        ) + b"data: [DONE]\n\n"

        class FakeRequest:
            headers = {}

            async def body(self):
                return body

        class FakeResponse:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            async def aiter_bytes(self):
                yield stream_body

            async def aclose(self):
                pass

        class FakeUpstreamClient:
            def build_request(self, method, endpoint, headers, content):
                return object()

            async def send(self, request, stream):
                return FakeResponse()

        with patch.object(proxy, "_resp_client", FakeUpstreamClient()):
            response = await proxy._forward_upstream(
                "/chat/completions",
                FakeRequest(),
                inject_gpt6_defaults=False,
            )
            chunks = [chunk async for chunk in response.body_iterator]

        stream = b"".join(chunks)
        self.assertIn(b'"content":"Ready."', stream)
        self.assertIn(b'"name":"lookup_weather"', stream)
        self.assertNotIn(b"reasoning_content", stream)
        self.assertIn(b"data: [DONE]", stream)

    async def test_stream_request_accepts_json_upstream_completion(self):
        body = proxy._json.dumps(
            {"model": "deepseek-v4.1-flash", "stream": True}
        ).encode()

        class FakeRequest:
            headers = {}

            async def body(self):
                return body

        class FakeResponse:
            status_code = 200
            headers = {"content-type": "application/json"}

            async def aread(self):
                return proxy._json.dumps({
                    "choices": [{
                        "index": 0,
                        "message": {
                            "content": "Ready.",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup_weather", "arguments": "{}"},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }]
                }).encode()

            async def aclose(self):
                pass

        class FakeUpstreamClient:
            def build_request(self, method, endpoint, headers, content):
                return object()

            async def send(self, request, stream):
                return FakeResponse()

        with patch.object(proxy, "_resp_client", FakeUpstreamClient()):
            response = await proxy._forward_upstream(
                "/chat/completions",
                FakeRequest(),
                inject_gpt6_defaults=False,
            )
            chunks = [chunk async for chunk in response.body_iterator]

        stream = b"".join(chunks)
        self.assertEqual(response.media_type, "text/event-stream")
        self.assertIn(b'"name":"lookup_weather"', stream)
        self.assertIn(b"data: [DONE]", stream)

    async def test_empty_chat_stream_returns_an_openai_error_event(self):
        body = proxy._json.dumps(
            {"model": "deepseek-v4.1-flash", "stream": True}
        ).encode()

        class FakeRequest:
            headers = {}

            async def body(self):
                return body

        class FakeResponse:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            async def aiter_bytes(self):
                yield (
                    b'data: {"choices":[{"index":0,"delta":'
                    b'{"reasoning_content":"private"},"finish_reason":null}]}\n\n'
                    b"data: [DONE]\n\n"
                )

            async def aclose(self):
                pass

        class FakeUpstreamClient:
            def build_request(self, method, endpoint, headers, content):
                return object()

            async def send(self, request, stream):
                return FakeResponse()

        with patch.object(proxy, "_resp_client", FakeUpstreamClient()):
            response = await proxy._forward_upstream(
                "/chat/completions",
                FakeRequest(),
                inject_gpt6_defaults=False,
            )
            chunks = [chunk async for chunk in response.body_iterator]

        stream = b"".join(chunks)
        self.assertIn(b"empty_upstream_response", stream)
        self.assertLess(
            stream.index(b"empty_upstream_response"),
            stream.index(b"data: [DONE]"),
        )
        self.assertEqual(stream.count(b"data: [DONE]"), 1)

    async def test_decompresses_supported_encodings_before_schema_sanitization(self):
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "continue"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "fetch_copilot_cli_documentation",
                        "parameters": {"type": "object", "required": None},
                    },
                }
            ],
        }
        encoded_payload = proxy._json.dumps(payload).encode()

        class FakeRequest:
            def __init__(self, encoding, body):
                self.headers = {
                    "content-encoding": encoding,
                    "transfer-encoding": "chunked",
                }
                self._body = body

            async def body(self):
                return self._body

        class FakeResponse:
            status_code = 200
            headers = {"content-type": "application/json"}

            async def aread(self):
                return b"{}"

            async def aclose(self):
                pass

        class FakeUpstreamClient:
            def build_request(self, method, endpoint, headers, content):
                self.forwarded_headers = headers
                self.forwarded_body = content
                return object()

            async def send(self, request, stream):
                return FakeResponse()

        compressors = {
            "gzip": gzip.compress,
            "deflate": zlib.compress,
            "br": brotli.compress,
            "zstd": zstandard.ZstdCompressor(write_content_size=False).compress,
        }
        for encoding, compress in compressors.items():
            with self.subTest(encoding=encoding):
                upstream = FakeUpstreamClient()
                request = FakeRequest(encoding, compress(encoded_payload))
                with patch.object(proxy, "_resp_client", upstream):
                    await proxy._forward_upstream(
                        "/chat/completions", request, inject_gpt6_defaults=False
                    )

                forwarded = proxy._json.loads(upstream.forwarded_body)
                parameters = forwarded["tools"][0]["function"]["parameters"]
                self.assertEqual(parameters["required"], [])
                self.assertNotIn("content-encoding", upstream.forwarded_headers)
                self.assertNotIn("transfer-encoding", upstream.forwarded_headers)


if __name__ == "__main__":
    unittest.main()
