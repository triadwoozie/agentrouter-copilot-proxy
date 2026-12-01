import unittest

import proxy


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


if __name__ == "__main__":
    unittest.main()
