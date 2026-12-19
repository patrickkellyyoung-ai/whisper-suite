"""Verify structured response and tool schemas agree on their shared types."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.structured_ask import StructuredAskError, StructuredSchema, structured_ask
from whisper_lang.ai.tool_decorator import tool
from whisper_lang.ai.tool_schema import (
    generate_tools, parse_signatures, to_anthropic_tool, to_openai_tool, validate_arguments,
)


@tool(description="Create a maintenance task")
def create_task(title: str, priority: int, effort: float, expedited: bool = False) -> dict:
    return {"title": title, "priority": priority, "effort": effort, "expedited": expedited}


SOURCE = """
// Create a maintenance task
pub fn create_task(
    title: String,
    priority: Int,
    effort: Float,
    expedited: Bool = false
) -> Any {
}
fn _internal() -> Int {
}
"""

STRUCTURED = StructuredSchema(
    "Task", {"title": str, "priority": int, "effort": float, "expedited": bool},
    required=("title", "priority", "effort"),
)


class SchemaParityTests(unittest.TestCase):
    def test_declaration_and_decorator_match_provider_shapes(self):
        openai = generate_tools(SOURCE)
        anthropic = generate_tools(SOURCE, dialect="anthropic")
        self.assertEqual(len(openai), 1)
        self.assertEqual(len(anthropic), 1)
        function = openai[0]["function"]
        decorated = create_task.__whisper_tool__
        self.assertEqual(function["name"], decorated["name"])
        self.assertEqual(function["description"], decorated["description"])
        schema = json.loads(json.dumps(function["parameters"]))
        self.assertEqual(schema, anthropic[0]["input_schema"])
        self.assertEqual(schema["required"], list(STRUCTURED.required_fields()))
        self.assertEqual(schema["required"], decorated["parameters"]["required"])
        self.assertEqual({name: field["type"] for name, field in schema["properties"].items()},
                         {name: field["type"] for name, field in decorated["parameters"]["properties"].items()})
        self.assertIs(schema["properties"]["expedited"]["default"], create_task("test", 0, 0.0)["expedited"])

    def test_runtime_accepts_and_rejects_the_same_declared_primitive_inputs(self):
        sig = parse_signatures(SOURCE)[0]
        original = {"title": "Fix index", "priority": 2, "effort": 3}
        self.assertEqual(validate_arguments(sig, original), [])
        validated = STRUCTURED.validate(original.copy())
        self.assertIsInstance(validated["effort"], float)
        self.assertIs(create_task(**validated)["expedited"], False)
        invalid = (
            {"title": "Fix index", "effort": 3}, original | {"priority": True},
            original | {"effort": True}, original | {"title": None}, original | {"expedited": "false"},
        )
        for data in invalid:
            with self.subTest(data=data):
                self.assertNotEqual(validate_arguments(sig, data), [])
                with self.assertRaises(StructuredAskError):
                    STRUCTURED.validate(data.copy())

    def test_nested_and_nullable_types_survive_provider_conversion(self):
        sig = parse_signatures("fn lookup(tags: List<String>, note: String? = null) -> Int {")[0]
        schema = to_openai_tool(sig)["function"]["parameters"]
        self.assertEqual(schema, to_anthropic_tool(sig)["input_schema"])
        tags = schema["properties"]["tags"]
        self.assertEqual(tags["type"], "array")
        self.assertEqual(tags["items"]["type"], "string")
        self.assertEqual({item["type"] for item in schema["properties"]["note"]["anyOf"]}, {"string", "null"})
        self.assertEqual(validate_arguments(sig, {"tags": ["one"], "note": None}), [])
        self.assertRegex(" ".join(validate_arguments(sig, {"tags": ["one"], "extra": 1})), "unknown argument")

    def test_repaired_structured_answer_can_call_the_tool(self):
        replies = iter([
            '{"title":"Fix index","priority":true,"effort":3}',
            '```json\n{"title":"Fix index","priority":2,"effort":3}\n```',
        ])
        prompts = []

        def responder(prompt: str) -> str:
            prompts.append(prompt)
            return next(replies)

        result = structured_ask("Describe the task", STRUCTURED, responder, max_retries=1)
        self.assertEqual(result.attempts, 2)
        self.assertIn("priority", prompts[1])
        self.assertIn("failed validation", prompts[1])
        self.assertEqual(validate_arguments(parse_signatures(SOURCE)[0], result.value), [])
        self.assertEqual(create_task(**result.value),
                         {"title": "Fix index", "priority": 2, "effort": 3.0, "expedited": False})


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SchemaParityTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("WHISP2_029_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
