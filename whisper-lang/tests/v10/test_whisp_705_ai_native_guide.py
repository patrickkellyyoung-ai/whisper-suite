"""Offline executable checks for the AI-native integration guide."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.ask_runtime import AskRuntime
from whisper_lang.ai.budget import Budget, BudgetExceeded, Usage
from whisper_lang.ai.privacy_policy import execute_with_fallback
from whisper_lang.ai.structured_ask import StructuredAskError, StructuredSchema, structured_ask
from whisper_lang.ai.approval_hook import ToolApprovalGuard, ToolPermissionDenied
from whisper_lang.ai.rag_helper import rag_answer

PASS = "WHISP-705 PASS"


def test_ask_success_and_failures():
    response = AskRuntime(handler=lambda prompt, options: prompt.upper(), model="local").ask("hello", temperature=0)
    assert response.ok and response.text == "HELLO" and response.model == "local"
    assert not AskRuntime().ask("hello").ok
    assert not AskRuntime(handler=lambda *_: "x").ask("  ").ok


def test_structured_result_and_rejection():
    result = structured_ask("extract", StructuredSchema("Task", {"title": str, "priority": int}),
                            lambda _prompt: '{"title":"Fix","priority":1}')
    assert result.value == {"title": "Fix", "priority": 1} and result.attempts == 1
    try:
        structured_ask("extract", StructuredSchema("Task", {"priority": int}),
                       lambda _prompt: '{"priority":true}', max_retries=0)
    except StructuredAskError:
        pass
    else:
        raise AssertionError("boolean must not pass integer schema")


def test_budget_reservation_and_exhaustion():
    budget = Budget(max_tokens=10)
    output = budget.run(lambda: "ok", reservation=Usage(tokens=8), meter=lambda _result: Usage(tokens=4))
    assert output == "ok" and budget.usage.tokens == 4
    try:
        budget.run(lambda: "should not execute", reservation=Usage(tokens=7), meter=lambda _r: Usage())
    except BudgetExceeded as exc:
        assert exc.dimension == "tokens"
    else:
        raise AssertionError("reservation above token limit must fail")


def test_local_fallback_tool_gate_and_citations():
    model, answer = execute_with_fallback(["openai:gpt", "ollama:llama"], lambda _spec: "answer", privacy="local")
    assert model == "ollama:llama" and answer == "answer"
    guard = ToolApprovalGuard(auto_allow={"read"})
    guard.authorize("read", {})
    try:
        guard.authorize("delete", {})
    except ToolPermissionDenied:
        pass
    else:
        raise AssertionError("unapproved tool must be denied")
    rag = rag_answer("cats", ["cats purr", "cars drive"], top_k=1)
    assert rag.citations and rag.citations[0]["index"] == 0


def main():
    for check in (test_ask_success_and_failures, test_structured_result_and_rejection,
                  test_budget_reservation_and_exhaustion, test_local_fallback_tool_gate_and_citations):
        check()
    guide = (ROOT / "docs" / "AI_NATIVE.md").read_text(encoding="utf-8")
    assert "tests/v10/test_whisp_705_ai_native_guide.py" in guide
    print(PASS)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
