"""WHISP2-095-R2: Swarm agent .wh cheat-sheet & few-shot prompt pack tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.unified_parser import FnDecl, ShaderBlock, parse_module  # noqa: E402
from whisper_lang.swarm_sdk import agent_wh_prompts as P  # noqa: E402
from whisper_lang.swarm_sdk.agent_wh_prompts import (  # noqa: E402
    CHEATSHEET,
    FEW_SHOT,
    PromptBudgetError,
    PromptPackError,
)
from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

TOKEN = "WHISP2-095-R2_OK"


def _fences_balanced(text: str) -> bool:
    return text.count("```") % 2 == 0


# ------------------------------------------------------------ pack integrity -
def test_pack_validates_and_exports_deterministically():
    report = P.validate_pack()
    assert report["ok"] is True
    assert report["issues"] == []
    assert report["cheatsheet_count"] == len(CHEATSHEET) == 15
    assert report["example_count"] == len(FEW_SHOT) == 10
    tags = set(report["tags"])
    for expected in ("basics", "lists", "structs", "tensor", "shader", "pipelines", "errors"):
        assert expected in tags
    data = P.pack_to_dict()
    assert data["pack_id"] == P.PACK_ID
    assert data["version"] == P.PACK_VERSION
    assert data["preamble"] == P.SYSTEM_PREAMBLE
    assert len(data["cheatsheet"]) == len(CHEATSHEET)
    assert len(data["examples"]) == len(FEW_SHOT)
    assert isinstance(data["examples"][0]["tags"], list)
    exported = P.export_json()
    assert exported == P.export_json()
    parsed = json.loads(exported)
    assert parsed == data
    assert "pyimport" in P.export_json(indent=None)
    assert "```" not in P.export_json()


def test_all_runtime_examples_execute_with_expected_output():
    runtime_examples = [ex for ex in FEW_SHOT if ex.verification == "runtime"]
    assert len(runtime_examples) >= 8
    for example in runtime_examples:
        assert "fn main(" in example.code, example.id
        _, printed, _ = run_whisper_program(
            example.code, source_path=None, call_main=True, capture_stdout=True
        )
        assert "\n".join(printed) == example.expected_output, example.id


def test_parse_and_shader_examples_verify_through_canonical_parser():
    by_id = {ex.id: ex for ex in FEW_SHOT}
    tensor_ex = by_id["tensor_add_decl"]
    module = parse_module(tensor_ex.code)
    fn = module.items[0]
    assert isinstance(fn, FnDecl)
    assert fn.params[0].type == "tensor<f32, [2, 2]>"
    assert fn.params[1].type == "tensor<f32, [2, 2]>"
    assert fn.return_type == "tensor<f32, [2, 2]>"
    shader_ex = by_id["wgsl_scale"]
    (block,) = parse_module(shader_ex.code).items
    assert isinstance(block, ShaderBlock)
    assert "@compute @workgroup_size(64)" in block.code
    assert "outp[i] = inp[i] * 2.0;" in block.code
    # non-runtime examples carry no fabricated output
    for ex in FEW_SHOT:
        if ex.verification != "runtime":
            assert ex.expected_output == ""


def test_every_cheatsheet_entry_is_verified_by_toolchain():
    runtime_entries = [e for e in CHEATSHEET if e.verification == "runtime"]
    assert len(runtime_entries) >= 12
    for entry in runtime_entries:
        _, printed, _ = run_whisper_program(
            entry.syntax, source_path=None, call_main=True, capture_stdout=True
        )
        assert printed, entry.key
        assert "fn main(" in entry.syntax, entry.key
    parse_entries = [e for e in CHEATSHEET if e.verification == "parse"]
    assert [e.key for e in parse_entries] == ["tensor_types"]
    fn = parse_module(parse_entries[0].syntax).items[0]
    assert isinstance(fn, FnDecl)
    assert fn.params[0].type == "tensor<f32, [2, 2]>"
    shader_entries = [e for e in CHEATSHEET if e.verification == "shader"]
    assert [e.key for e in shader_entries] == ["shader_blocks"]
    items = parse_module(shader_entries[0].syntax).items
    assert isinstance(items[0], ShaderBlock)
    assert isinstance(items[1], FnDecl)
    assert "outp[i] = inp[i] * 2.0;" in items[0].code


# ------------------------------------------------------------- selection -----
def test_cheatsheet_filtering_by_topic_key_tag():
    assert len(P.cheatsheet()) == len(CHEATSHEET)
    listed = P.cheatsheet(topics="lists")
    assert [e.key for e in listed] == ["lists"]
    strings = P.cheatsheet(topics=["strings"])
    assert [e.key for e in strings] == ["strings"]
    ai = P.cheatsheet(topics="ai-native")
    assert [e.key for e in ai] == ["tensor_types", "shader_blocks"]
    by_tag = P.cheatsheet(tags=["pipelines", "match"])
    assert [e.key for e in by_tag] == ["pipelines", "match_cases"]
    combined = P.cheatsheet(topics=["basics", "loops"], tags=["loops"])
    assert [e.key for e in combined] == ["loops"]
    assert P.cheatsheet(topics=["lists"], tags=["ai-native"]) == []
    with pytest.raises(PromptPackError, match="unknown topic"):
        P.cheatsheet(topics="no-such-topic")
    with pytest.raises(PromptPackError, match="unknown tag"):
        P.cheatsheet(tags=["not-a-tag"])
    with pytest.raises(PromptPackError, match="non-empty strings"):
        P.cheatsheet(topics=[""])
    with pytest.raises(PromptPackError, match="non-empty strings"):
        P.cheatsheet(tags=123)
    assert sorted(P.all_tags()) == P.validate_pack()["tags"]


def test_examples_filtering_by_ids_tags_and_limit():
    assert len(P.examples()) == len(FEW_SHOT)
    ordered = P.examples(ids=["pipeline_double", "hello_world"])
    assert [e.id for e in ordered] == ["pipeline_double", "hello_world"]
    assert P.examples(example_ids=["struct_point"])[0].title == "Struct construction and field access"
    tagged = P.examples(tags=["structs"])
    assert [e.id for e in tagged] == ["struct_point"]
    interop = P.examples(tags="interop")
    assert [e.id for e in interop] == ["pyimport_math"]
    limited = P.examples(limit=3)
    assert [e.id for e in limited] == ["hello_world", "loop_sum", "struct_point"]
    both = P.examples(ids=["result_half", "loop_sum"], tags=["lists"])
    assert [e.id for e in both] == ["loop_sum"]
    assert P.examples(tags=["shader"])[0].id == "wgsl_scale"
    with pytest.raises(PromptPackError, match="unknown example id"):
        P.examples(ids=["missing"])
    with pytest.raises(PromptPackError, match="unknown tag"):
        P.examples(tags=["bogus"])
    with pytest.raises(PromptPackError, match="either ids or example_ids"):
        P.examples(ids=["hello_world"], example_ids=["hello_world"])
    for bad in (0, -1, True, "3"):
        with pytest.raises(PromptPackError, match="limit"):
            P.examples(limit=bad)


# -------------------------------------------------------------- rendering ----
def test_render_helpers_emit_balanced_markdown_fences():
    entries = P.cheatsheet(topics="lists")
    rendered_entry = P.render_cheatsheet(entries)
    assert "### lists: Lists and mutation" in rendered_entry
    assert "```whisper" in rendered_entry
    assert _fences_balanced(rendered_entry)
    assert "List literals use" in rendered_entry

    runtime_ex = P.examples(ids=["hello_world"])[0]
    rendered_ex = P.render_example(runtime_ex)
    assert "### Example hello_world: Print a greeting" in rendered_ex
    assert "**Request:**" in rendered_ex
    assert "**Expected output:**" in rendered_ex
    assert "```text\nhello whisper\n```" in rendered_ex
    assert _fences_balanced(rendered_ex)

    parse_ex = P.examples(ids=["tensor_add_decl"])[0]
    rendered_parse = P.render_example(parse_ex)
    assert "(verified via parse; no runtime output)" in rendered_parse
    assert "Expected output" not in rendered_parse
    assert _fences_balanced(rendered_parse)

    shader_ex = P.examples(ids=["wgsl_scale"])[0]
    assert "(verified via shader; no runtime output)" in P.render_example(shader_ex)
    joined = P.render_examples(P.examples(limit=2))
    assert "Example hello_world" in joined and "Example loop_sum" in joined
    assert _fences_balanced(joined)


def test_estimate_tokens_behavior():
    assert P.estimate_tokens("") == 0
    assert P.estimate_tokens("abcd") == 1
    assert P.estimate_tokens("abcde") == 2
    short = P.estimate_tokens("hello")
    long = P.estimate_tokens("hello " * 100)
    assert long > short > 0
    with pytest.raises(PromptPackError):
        P.estimate_tokens(None)


# ---------------------------------------------------------- prompt building --
def test_build_system_prompt_default_contains_full_pack():
    bundle = P.build_prompt_bundle()
    prompt = bundle["prompt"]
    assert prompt == P.build_system_prompt()
    assert bundle["truncated"] is False
    assert bundle["chars"] == len(prompt)
    assert bundle["estimated_tokens"] == P.estimate_tokens(prompt)
    assert bundle["included_entry_keys"] == [e.key for e in CHEATSHEET]
    assert bundle["included_example_ids"] == [e.id for e in FEW_SHOT]
    assert P.SYSTEM_PREAMBLE in prompt
    assert "## Whisper Lang Cheat Sheet" in prompt
    assert "## Few-Shot Examples" in prompt
    assert _fences_balanced(prompt)
    for entry in CHEATSHEET:
        assert f"### {entry.key}: {entry.title}" in prompt
        assert entry.syntax.rstrip() in prompt
        assert entry.notes in prompt
    for example in FEW_SHOT:
        assert f"### Example {example.id}: {example.title}" in prompt
        assert example.request in prompt
        assert example.code.rstrip() in prompt
    assert "```text\nhalf=21.0\nerr=True\n```" in prompt


def test_build_prompt_filters_and_options():
    lists_only = P.build_system_prompt(topics=["lists"], include_examples=False)
    assert "### lists: Lists and mutation" in lists_only
    assert "### loop_sum" not in lists_only and "Example hello_world" not in lists_only
    assert "## Few-Shot Examples" not in lists_only
    assert "## Whisper Lang Cheat Sheet" in lists_only

    examples_only = P.build_system_prompt(
        include_cheatsheet=False, example_ids=["pipeline_double", "hello_world"]
    )
    assert "## Whisper Lang Cheat Sheet" not in examples_only
    assert "Example pipeline_double" in examples_only
    assert "Example hello_world" in examples_only
    assert "Example struct_point" not in examples_only
    order = examples_only.index("Example pipeline_double") < examples_only.index("Example hello_world")
    assert order

    by_tag = P.build_prompt_bundle(tags=["ai-native"])
    assert by_tag["included_entry_keys"] == ["tensor_types", "shader_blocks"]
    assert by_tag["included_example_ids"] == ["tensor_add_decl", "wgsl_scale"]
    assert "### hello_world" not in by_tag["prompt"]

    custom = P.build_system_prompt(preamble="  Custom agent instructions.  ")
    assert custom.startswith("Custom agent instructions.")
    assert P.SYSTEM_PREAMBLE not in custom

    with pytest.raises(PromptPackError, match="nothing to include"):
        P.build_system_prompt(include_cheatsheet=False, include_examples=False)
    with pytest.raises(PromptPackError, match="topics filter requires"):
        P.build_system_prompt(topics=["lists"], include_cheatsheet=False)
    with pytest.raises(PromptPackError, match="example_ids requires"):
        P.build_system_prompt(example_ids=["hello_world"], include_examples=False)
    with pytest.raises(PromptPackError, match="preamble"):
        P.build_system_prompt(preamble="   ")
    with pytest.raises(PromptPackError, match="no cheatsheet entries"):
        P.build_system_prompt(topics=["lists"], tags=["ai-native"])
    with pytest.raises(PromptPackError, match="no examples"):
        P.build_system_prompt(
            include_cheatsheet=False, tags=["lists"], example_ids=["hello_world"]
        )


def test_build_prompt_budget_keeps_whole_blocks_and_balanced_fences():
    full = P.build_system_prompt()
    exact = P.build_prompt_bundle(max_chars=len(full))
    assert exact["prompt"] == full
    assert exact["truncated"] is False
    assert len(exact["included_entry_keys"]) == len(CHEATSHEET)
    assert len(exact["included_example_ids"]) == len(FEW_SHOT)

    budget = len(full) // 2
    partial = P.build_prompt_bundle(max_chars=budget)
    assert partial["truncated"] is True
    assert partial["chars"] == len(partial["prompt"]) <= budget
    assert partial["estimated_tokens"] == P.estimate_tokens(partial["prompt"])
    assert _fences_balanced(partial["prompt"])
    # included blocks are a prefix of the pack order
    all_entries = [e.key for e in CHEATSHEET]
    assert all_entries[: len(partial["included_entry_keys"])] == partial["included_entry_keys"]
    all_examples = [e.id for e in FEW_SHOT]
    assert all_examples[: len(partial["included_example_ids"])] == partial["included_example_ids"]
    # no partial fenced blocks
    assert partial["prompt"].count("```") % 2 == 0

    small = P.build_prompt_bundle(topics=["lists"], include_examples=False, max_chars=10000)
    assert small["truncated"] is False
    budget_mid = len(small["prompt"]) - 10
    # dropping the cheatsheet entry leaves only preamble -> budget error
    with pytest.raises(PromptBudgetError, match="too small"):
        P.build_prompt_bundle(topics=["lists"], include_examples=False, max_chars=budget_mid)
    with pytest.raises(PromptBudgetError, match="too small"):
        P.build_prompt_bundle(max_chars=1)
    for bad in (0, -10, True, "100"):
        with pytest.raises(PromptPackError, match="max_chars"):
            P.build_prompt_bundle(max_chars=bad)


# -------------------------------------------------------------- chat turns ---
def test_few_shot_messages_structure_and_filters():
    messages = P.few_shot_messages()
    assert len(messages) == 1 + 2 * len(FEW_SHOT)
    assert messages[0]["role"] == "system"
    assert P.SYSTEM_PREAMBLE in messages[0]["content"]
    assert "## Whisper Lang Cheat Sheet" in messages[0]["content"]
    assert "### Example hello_world" not in messages[0]["content"]
    assert _fences_balanced(messages[0]["content"])
    for index, example in enumerate(FEW_SHOT):
        user = messages[1 + index * 2]
        assistant = messages[2 + index * 2]
        assert user == {"role": "user", "content": example.request}
        assert assistant["role"] == "assistant"
        assert assistant["content"].startswith("```whisper\n")
        assert example.code.rstrip() in assistant["content"]
        assert assistant["content"].rstrip().endswith("```")
        assert _fences_balanced(assistant["content"])
    filtered = P.few_shot_messages(tags=["structs"])
    assert len(filtered) == 3
    assert filtered[0]["role"] == "system"
    assert filtered[1]["content"] == FEW_SHOT[2].request
    assert "x={p.x} y={p.y}" in filtered[2]["content"]
    plain = P.few_shot_messages(include_cheatsheet=False, example_ids=["hello_world"])
    assert len(plain) == 3
    assert plain[0]["content"] == P.SYSTEM_PREAMBLE
    ordered = P.few_shot_messages(example_ids=["pipeline_double", "match_label"])
    assert ordered[1]["content"] == P.FEW_SHOT[5].request
    assert ordered[3]["content"] == P.FEW_SHOT[4].request
    custom = P.few_shot_messages(preamble="Only custom.")
    assert custom[0]["content"].startswith("Only custom.")
    with pytest.raises(PromptPackError, match="preamble"):
        P.few_shot_messages(preamble=123)
    with pytest.raises(PromptPackError, match="preamble"):
        P.few_shot_messages(preamble="  ")


def main() -> int:
    rc = pytest.main([str(Path(__file__)), "-q", "-p", "no:cacheprovider"])
    if rc == pytest.ExitCode.OK:
        print(TOKEN)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
