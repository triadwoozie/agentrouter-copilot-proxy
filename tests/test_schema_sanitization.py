import gzip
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


class CompressedSchemaForwardingTests(unittest.IsolatedAsyncioTestCase):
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
