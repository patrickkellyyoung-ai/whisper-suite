"""APEX2-009 acceptance: token estimation, context trimming, budget enforcement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.crosstalk_loop import CrosstalkMessage
from apex.personas_v2.persona_budget import (
    ContextTrimmer, PersonaBudget, PersonaBudgetError, assemble_prompt,
    estimate_tokens,
)
from apex.personas_v2.persona_models import PersonaModelPolicy

POL_FAST = PersonaModelPolicy("nova", preferred_tier="local-fast",
                              max_tokens_per_turn=4096)
POL_DEEP = PersonaModelPolicy("rex", preferred_tier="local-deep",
                              required_capabilities=frozenset({"structured_output"}),
                              fallbacks=("cloud",), max_tokens_per_turn=16384)


def _raises(fn):
    try:
        fn()
        raise AssertionError("expected PersonaBudgetError")
    except PersonaBudgetError:
        pass


def _contrib(i, text):
    return CrosstalkMessage(turn_id="t", seq=i, persona_id="arch",
                            display_name="arch", content=text)


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 400) == 100
    _raises(lambda: estimate_tokens(123))  # type: ignore[arg-type]


def test_effective_budget_uses_cap_and_context():
    trimmer = ContextTrimmer(reserve_completion_tokens=512)
    # fast model 32768 ctx, cap 4096 -> cap wins
    assert trimmer.effective_budget(POL_FAST, "qwen3.5-4b-local") == 4096
    # deep model 65536, cap 16384 -> cap wins
    assert trimmer.effective_budget(POL_DEEP, "qwen3.5-9b-local") == 16384
    uncapped = PersonaModelPolicy("free", preferred_tier="cloud")
    assert trimmer.effective_budget(uncapped, "cloud-pro") == 128000 - 512
    _raises(lambda: trimmer.effective_budget(POL_FAST, "no-such-model"))
    _raises(lambda: trimmer.effective_budget(
        uncapped, "cloud-mini", completion_reserve=40000))


def test_trim_keeps_everything_when_it_fits():
    trimmer = ContextTrimmer()
    result = trimmer.trim(
        "nova", POL_FAST, "qwen3.5-4b-local",
        system_prompt="You are Nova.",
        history=[_contrib(0, "first thought"), _contrib(1, "second thought")],
        memories=["likes tea"])
    assert result.dropped_messages == 0 and result.dropped_memories == 0
    assert result.estimated_tokens <= result.budget_tokens
    assert "arch: first thought" in result.prompt_text()
    assert "[memory] likes tea" in result.prompt_text()


def test_trim_drops_memories_then_oldest_history():
    # cap 4096 tokens; build history far beyond it with 100-char lines (25 tok each)
    trimmer = ContextTrimmer()
    history = [_contrib(i, "x" * 100) for i in range(200)]  # ~200*(25+3) = 5600 tok
    result = trimmer.trim(
        "nova", POL_FAST, "qwen3.5-4b-local",
        system_prompt="sys",
        history=history,
        memories=["m" * 400, "n" * 400])  # 100 tok each, lowest priority
    assert result.estimated_tokens <= result.budget_tokens
    assert result.dropped_memories == 2       # memories sacrificed first
    assert result.dropped_messages > 0
    # surviving history is the newest tail
    assert result.messages[-1].startswith("arch: " + "x" * 20)


def test_trim_truncates_newest_line_as_last_resort():
    trimmer = ContextTrimmer()
    # One gigantic newest line: cannot drop it without losing everything,
    # so the trimmer truncates it with the elision marker.
    result = trimmer.trim(
        "nova", POL_FAST, "qwen3.5-4b-local",
        system_prompt="sys",
        history=[_contrib(0, "y" * 20000)])
    assert result.truncated is True
    assert result.estimated_tokens <= result.budget_tokens
    assert result.messages[-1].startswith("arch: ")


def test_system_prompt_alone_over_budget_refused():
    trimmer = ContextTrimmer()
    _raises(lambda: trimmer.trim(
        "nova", POL_FAST, "qwen3.5-4b-local",
        system_prompt="z" * 20000))  # 5000 tok > 4096 cap


def test_budget_caps_and_sliding_window():
    now = [1000.0]
    budget = PersonaBudget(per_turn_tokens=1000, per_day_tokens=2500,
                           clock=lambda: now[0])
    budget.charge("nova", 900)
    assert budget.remaining("nova")["spent_in_window"] == 900
    assert budget.remaining("nova")["per_day_remaining"] == 1600
    _raises(lambda: budget.charge("nova", 1001))        # per-turn cap
    budget.charge("nova", 900)
    budget.charge("nova", 700)                          # window total 2500
    _raises(lambda: budget.charge("nova", 1))           # daily cap hit
    # other personas unaffected
    assert budget.remaining("rex")["spent_in_window"] == 0
    # slide the window past the charges: capacity returns
    now[0] += 86401
    assert budget.remaining("nova")["spent_in_window"] == 0
    budget.charge("nova", 1000)
    _raises(lambda: PersonaBudget(per_turn_tokens=0))


def test_assemble_prompt_charges_estimate():
    trimmer = ContextTrimmer()
    budget = PersonaBudget(per_turn_tokens=100000, per_day_tokens=100000,
                           clock=lambda: 0.0)
    prompt = assemble_prompt(
        trimmer, budget, POL_FAST, "qwen3.5-4b-local",
        system_prompt="You are Nova.",
        history=[_contrib(0, "hello there")])
    assert budget.remaining("nova")["spent_in_window"] == prompt.estimated_tokens
    assert prompt.estimated_tokens > 0


def main():
    test_estimate_tokens()
    test_effective_budget_uses_cap_and_context()
    test_trim_keeps_everything_when_it_fits()
    test_trim_drops_memories_then_oldest_history()
    test_trim_truncates_newest_line_as_last_resort()
    test_system_prompt_alone_over_budget_refused()
    test_budget_caps_and_sliding_window()
    test_assemble_prompt_charges_estimate()
    print("APEX2-009_OK: context trims to budget and persona spend is capped")


if __name__ == "__main__":
    main()
