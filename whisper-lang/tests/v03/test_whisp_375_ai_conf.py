"""WHISP-375 deterministic conformance tests for AI-native runtime primitives."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.ask_runtime import AskRuntime
from whisper_lang.ai.agent_dsl import WhisperAgent
from whisper_lang.ai.prompt_dsl import PromptTemplate
from whisper_lang.ai.structured_ask import StructuredAskError, StructuredSchema, extract_json_payload, structured_ask
from whisper_lang.ai.think_parser import ReasoningFilter, ThinkParser
from whisper_lang.ai.tool_decorator import tool
from whisper_lang.ai.tool_schema import generate_tools, parse_signatures, validate_arguments


def test_ask_runtime_handles_injected_provider_empty_prompt_and_provider_errors():
    calls = []
    runtime = AskRuntime(handler=lambda prompt, options: calls.append((prompt, options)) or "answer:42", model="test")
    response = runtime.ask("calculate", temperature=0)
    assert response.ok and response.text == "answer:42" and response.model == "test"
    assert calls == [("calculate", {"temperature": 0})]
    assert not runtime.ask("  ").ok
    failed = AskRuntime(handler=lambda _p, _o: (_ for _ in ()).throw(RuntimeError("provider down"))).ask("x")
    assert not failed.ok and "provider down" in failed.error


def test_structured_extraction_retries_malformed_json_then_validates_typed_fields():
    schema = StructuredSchema("Invoice", {"id": str, "amount": float, "paid": bool})
    responses = iter(["not json", '```json\n{"id":"A-1","amount":42,"paid":true}\n```'])
    prompts = []
    result = structured_ask("extract", schema, lambda prompt: prompts.append(prompt) or next(responses), max_retries=1)
    assert result.attempts == 2
    assert result.value == {"id": "A-1", "amount": 42.0, "paid": True}
    assert "Return ONLY valid JSON" in prompts[0] and "Previous output failed validation" in prompts[1]
    assert extract_json_payload("prefix ```json\n{\"ok\":true}\n``` suffix") == {"ok": True}


def test_structured_schema_rejects_bool_as_int_missing_fields_and_exhausted_retries():
    schema = StructuredSchema("Task", {"title": str, "priority": int})
    with pytest.raises(StructuredAskError, match="expected int, got bool"):
        schema.validate({"title": "x", "priority": True})
    with pytest.raises(StructuredAskError, match="Missing required field"):
        schema.validate({"title": "x"})
    with pytest.raises(StructuredAskError, match="Failed after 2 attempts"):
        structured_ask("task", schema, lambda _p: '{"title":"x"}', max_retries=1)


def test_whisper_tool_signatures_generate_provider_schema_and_validate_arguments():
    source = '''# Search local documents
fn search(query: String, limit: Int = 5) -> List<String>:
    return []
'''
    signature, = parse_signatures(source, module="docs")
    assert signature.tool_name() == "docs.search"
    assert signature.required == ["query"]
    tool_spec, = generate_tools(source, dialect="openai", module="docs")
    params = tool_spec["function"]["parameters"]
    assert params["properties"]["query"]["type"] == "string"
    assert params["properties"]["query"]["x-whisper-type"] == "String"
    assert params["properties"]["limit"]["default"] == 5
    assert validate_arguments(signature, {"query": "atlas"}) == []
    assert "missing required argument 'query'" in validate_arguments(signature, {"limit": 2})
    assert "unknown argument 'extra'" in validate_arguments(signature, {"query": "atlas", "extra": 1})


def test_prompt_template_types_variables_and_few_shot_order():
    prompt = PromptTemplate("Summarize {{ text }} for {{ audience }}.", {"text": str, "audience": str})
    prompt.add_example("short input", "short summary")
    rendered = prompt.render(text="release notes", audience="engineers")
    assert rendered.startswith("Input: short input\nOutput: short summary\n\n")
    assert rendered.endswith("Summarize release notes for engineers.")
    with pytest.raises(TypeError, match="expected str"):
        prompt.render(text=4, audience="engineers")


def test_agent_executes_registered_tool_then_returns_final_answer_and_bounds_steps():
    def model(history):
        if not any(turn.role == "tool" for turn in history):
            return {"tool": "add", "args": {"a": 20, "b": 22}}
        return {"final": "42"}

    agent = WhisperAgent("calc", "Use tools for arithmetic", model, max_steps=2)
    agent.register_tool("add", lambda a, b: a + b)
    assert agent.run("20+22") == "42"
    looping = WhisperAgent("loop", "", lambda _history: {"tool": "ping", "args": {}}, max_steps=2)
    looping.register_tool("ping", lambda: "pong")
    with pytest.raises(RuntimeError, match="exceeded max_steps=2"):
        looping.run("continue")


def test_tool_decorator_exports_typed_json_schema():
    @tool(description="Multiply two values")
    def multiply(a: int, b: float, exact: bool = False) -> float:
        return a * b if exact else float(a * b)

    meta = multiply.__whisper_tool__
    assert meta["name"] == "multiply"
    assert meta["description"] == "Multiply two values"
    assert meta["parameters"]["properties"] == {
        "a": {"type": "integer"}, "b": {"type": "number"}, "exact": {"type": "boolean"}
    }
    assert meta["parameters"]["required"] == ["a", "b"]


def test_reasoning_markers_can_be_split_across_chunks_without_leaking_reasoning():
    parser = ThinkParser()
    parser.feed_all(["analysis <thi", "nk>private</think> ", "answer"])
    parsed = parser.to_message()
    assert parsed.reasoning == "private"
    assert parsed.answer == "analysis  answer"
    filt = ReasoningFilter()
    visible = "".join(filt.feed(chunk) for chunk in ("<think>secret</thi", "nk>visible")) + filt.flush()
    assert visible == "visible"


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP375_AI_CONFORMANCE_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
