"""Fit complete text-chat turns into a native model's token budget."""
from __future__ import annotations

import sys
import unittest
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class BudgetTrim:
    messages: tuple[dict[str, str], ...]
    prompt_tokens: int
    available_prompt_tokens: int
    dropped_turns: int


def trim_conversation(
    messages: Sequence[Mapping[str, str]], *,
    count_prompt_tokens: Callable[[Sequence[Mapping[str, str]]], int],
    context_limit: int, completion_reserve: int = 0,
) -> BudgetTrim:
    """Keep the system prompt and most recent user turn; drop older pairs.

    The callback must count the complete serialized prompt with the model's
    actual template and tokenizer, including BOS and the generation suffix.
    """
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError("context_limit must be a positive integer")
    if type(completion_reserve) is not int or not 0 <= completion_reserve < context_limit:
        raise ValueError("completion_reserve must be nonnegative and smaller than context_limit")
    history = []
    system = ()
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
            raise ValueError(f"Message {index} must have text content")
        role = message.get("role")
        if index == 0 and role == "system":
            system = (dict(message),)
        else:
            expected = "assistant" if len(history) % 2 else "user"
            if role != expected:
                raise ValueError(f"Message {index}: expected {expected}, got {role!r}")
            history.append(dict(message))
    if not history or not len(history) % 2:
        raise ValueError("Generation history must end with a user message")

    limit = context_limit - completion_reserve
    for dropped, offset in enumerate(range(0, len(history), 2)):
        candidate = system + tuple(history[offset:])
        count = count_prompt_tokens(candidate)
        if type(count) is not int or count < 0:
            raise ValueError("Tokenizer must return a nonnegative integer count")
        if count <= limit:
            return BudgetTrim(candidate, count, limit, dropped)
    raise ValueError(f"The system and latest user message require {count} tokens; budget is {limit}")


class BudgetTests(unittest.TestCase):
    def test_exact_budget_with_actual_native_template_and_tokenizer(self):
        from atlas.api.routes_ollama import ByteTokenizer
        from atlas.native.text.builtin_templates import render_builtin

        tokenizer = ByteTokenizer()

        def count(messages):
            return len(tokenizer.encode(render_builtin("chatml", messages)))

        messages = [{"role": role, "content": text} for role, text in
                    (("system", "instructions"), ("user", "old"), ("assistant", "reply"),
                     ("user", "middle"), ("assistant", "r"), ("user", "caf\u00e9"))]
        kept = (messages[0], *messages[3:])
        budget = count(kept)
        result = trim_conversation(messages, count_prompt_tokens=count,
                                   context_limit=budget + 11, completion_reserve=11)
        self.assertEqual(result, BudgetTrim(kept, budget, budget, 1))
        short = trim_conversation(messages, count_prompt_tokens=count, context_limit=budget - 1)
        self.assertEqual(short.messages, (messages[0], messages[-1]))
        self.assertEqual(short.dropped_turns, 2)
        self.assertEqual(len(messages), 6)
        with self.assertRaisesRegex(ValueError, "latest user message"):
            trim_conversation(messages, count_prompt_tokens=count, context_limit=count(short.messages) - 1)

    def test_invalid_turn_structure_fails_before_tokenization(self):
        def no_count(_):
            self.fail("Invalid conversation reached tokenizer")

        for roles in ([], ["system"], ["assistant"], ["user", "assistant"],
                      ["user", "system", "user"], ["user", "tool", "user"]):
            with self.subTest(roles=roles), self.assertRaises(ValueError):
                trim_conversation([{"role": role, "content": "text"} for role in roles],
                                  count_prompt_tokens=no_count, context_limit=32)

    def test_invalid_budget_or_tokenizer_output(self):
        prompt = [{"role": "user", "content": "text"}]
        with self.assertRaisesRegex(ValueError, "completion_reserve"):
            trim_conversation(prompt, count_prompt_tokens=lambda _: 4, context_limit=4, completion_reserve=4)
        with self.assertRaisesRegex(ValueError, "Tokenizer"):
            trim_conversation(prompt, count_prompt_tokens=lambda _: True, context_limit=4)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BudgetTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_107_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
