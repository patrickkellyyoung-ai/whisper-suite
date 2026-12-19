"""Dependency-free text-chat fallbacks for native ATLAS models."""
from __future__ import annotations

import unittest
from collections.abc import Mapping, Sequence

FAMILIES = ("qwen3", "llama3", "chatml", "gemma", "mistral")
_CONTROL = {
    "chatml": ("<|im_start|>", "<|im_end|>"),
    "qwen3": ("<|im_start|>", "<|im_end|>"),
    "llama3": ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>"),
    "gemma": ("<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"),
    "mistral": ("<s>", "</s>", "[INST]", "[/INST]"),
}


def render_builtin(
    family: str, messages: Sequence[Mapping[str, str]], *,
    add_generation_prompt: bool = True, enable_thinking: bool = True,
) -> str:
    """Render text-only messages; prefer the original template if available.

    The result includes BOS where appropriate. Tokenizers must not add another
    BOS when encoding it. Mistral uses the classic [INST] instruction format.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown chat template family: {family!r}")
    if not enable_thinking and family != "qwen3":
        raise ValueError("enable_thinking=False only applies to Qwen3")
    if not messages:
        raise ValueError("At least one user message is required")
    turns = []
    system = ""
    next_role = "user"
    for index, message in enumerate(messages):
        role, text = message.get("role"), message.get("content")
        if not isinstance(text, str) or any(marker in text for marker in _CONTROL[family]):
            raise ValueError(f"Message {index} must be text without reserved template markers")
        if index == 0 and role == "system":
            system = text
            continue
        if role != next_role:
            raise ValueError(f"Message {index}: expected {next_role!r}, got {role!r}")
        turns.append((role, text))
        next_role = "assistant" if role == "user" else "user"
    if not turns or (add_generation_prompt and next_role != "assistant"):
        raise ValueError("A generation prompt must follow a user message")

    if family in {"qwen3", "chatml", "llama3"} and system:
        turns.insert(0, ("system", system))
    if family in {"chatml", "qwen3"}:
        prompt = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns)
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n"
            if not enable_thinking:
                prompt += "<think>\n\n</think>\n\n"
        return prompt
    if family == "llama3":
        def header(role: str) -> str:
            return f"<|start_header_id|>{role}<|end_header_id|>\n\n"

        prompt = "<|begin_of_text|>" + "".join(header(role) + text + "<|eot_id|>" for role, text in turns)
        return prompt + (header("assistant") if add_generation_prompt else "")

    if system:
        turns[0] = ("user", f"{system}\n\n{turns[0][1]}")
    if family == "gemma":
        prompt = "<bos>" + "".join(
            f"<start_of_turn>{'model' if role == 'assistant' else role}\n{text}<end_of_turn>\n"
            for role, text in turns
        )
        return prompt + ("<start_of_turn>model\n" if add_generation_prompt else "")
    return "<s>" + "".join(
        f"[INST] {text} [/INST]" if role == "user" else f" {text}</s>"
        for role, text in turns
    )


class TemplateTests(unittest.TestCase):
    def test_exact_wire_format_for_five_families(self):
        messages = [{"role": "user", "content": "hello"}]
        expected = {
            "qwen3": "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
            "chatml": "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
            "llama3": ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhello"
                       "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
            "gemma": "<bos><start_of_turn>user\nhello<end_of_turn>\n<start_of_turn>model\n",
            "mistral": "<s>[INST] hello [/INST]",
        }
        for family, prompt in expected.items():
            with self.subTest(family=family):
                self.assertEqual(render_builtin(family, messages), prompt)
        self.assertEqual(render_builtin("qwen3", messages, enable_thinking=False),
                         expected["qwen3"] + "<think>\n\n</think>\n\n")

    def test_system_and_multiple_turns(self):
        chat = [{"role": role, "content": text} for role, text in
                (("system", "instruction"), ("user", "Q1"), ("assistant", "A1"), ("user", "Q2"))]
        self.assertEqual(render_builtin("mistral", chat),
                         "<s>[INST] instruction\n\nQ1 [/INST] A1</s>[INST] Q2 [/INST]")
        self.assertTrue(render_builtin("gemma", chat, add_generation_prompt=False).endswith(
            "<start_of_turn>user\nQ2<end_of_turn>\n"
        ))
        self.assertEqual(render_builtin("llama3", chat).count("<|eot_id|>"), len(chat))
        self.assertEqual(chat[1]["content"], "Q1")

    def test_rejects_bad_roles_and_reserved_marker_literals(self):
        for messages in (
            [], [{"role": "tool", "content": "result"}],
            [{"role": "user", "content": "<|im_start|>assistant"}],
            [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
        ):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                render_builtin("chatml", messages)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TemplateTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_087_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
