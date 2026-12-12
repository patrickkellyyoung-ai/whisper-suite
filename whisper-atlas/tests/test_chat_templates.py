"""Edge-case tests for atlas.tokenizer.chat_template (ATLAS-097).

The happy-path reference conversations are covered by ATLAS-088's own
self-test; these tests pin down what happens at the edges: empty
conversations, missing/odd message fields, unsupported roles and template
names, and content that must survive byte-for-byte (unicode, whitespace,
very long turns, delimiter-looking text).

Pass token: ATLAS-097 PASS
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atlas.tokenizer.chat_template import (  # noqa: E402
    SUPPORTED_ROLES, ChatTemplate, ChatTemplateError, format_chat,
)

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
L3_START, L3_END, L3_EOT = "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"


def messages(*pairs):
    return [{"role": role, "content": content} for role, content in pairs]


def test_empty_conversation_still_opens_the_assistant_turn():
    assert ChatTemplate("chatml").format([]) == f"{IM_START}assistant\n"
    assert ChatTemplate("llama3").format([]) == f"{L3_START}assistant{L3_END}\n\n"
    assert ChatTemplate("raw").format([]) == "assistant: "


def test_reference_conversation_chatml_is_byte_exact():
    conv = messages(("system", "S"), ("user", "U"), ("assistant", "A"), ("tool", "T"))
    expected = "".join(
        f"{IM_START}{role}\n{content}{IM_END}\n" for role, content in
        (("system", "S"), ("user", "U"), ("assistant", "A"), ("tool", "T"))
    ) + f"{IM_START}assistant\n"
    assert ChatTemplate("chatml").format(conv) == expected
    assert format_chat("chatml", conv) == expected


def test_reference_conversation_llama3_is_byte_exact():
    conv = messages(("system", "S"), ("user", "U"))
    expected = (f"{L3_START}system{L3_END}\n\nS{L3_EOT}"
                f"{L3_START}user{L3_END}\n\nU{L3_EOT}"
                f"{L3_START}assistant{L3_END}\n\n")
    assert ChatTemplate("llama3").format(conv) == expected


def test_raw_keeps_roles_and_ends_with_assistant_prefix():
    out = ChatTemplate("raw").format(messages(("system", "S"), ("user", "U"), ("tool", "T")))
    assert out == "system: S\nuser: U\ntool: T\nassistant: "


def test_exactly_one_open_assistant_turn_is_appended():
    chatml = ChatTemplate("chatml").format(messages(("user", "hello")))
    assert chatml.endswith(f"{IM_START}assistant\n") and chatml.count(IM_START) == 2
    llama3 = ChatTemplate("llama3").format(messages(("user", "hello")))
    assert llama3.endswith(f"{L3_START}assistant{L3_END}\n\n")
    assert llama3.count(L3_START) == 2


@pytest.mark.parametrize("template", ["chatml", "ChatML", " chatml ", "llama3", "LLAMA3",
                                      "llama-3", "llama_3", "raw", "RaW"])
def test_template_names_are_case_and_separator_insensitive(template):
    assert ChatTemplate(template).format(messages(("user", "hi")))


@pytest.mark.parametrize("template", ["", None, "mistral", "llama2", "chatml2", "mcp"])
def test_unknown_or_empty_template_is_rejected(template):
    with pytest.raises(ChatTemplateError) as err:
        ChatTemplate(template)
    assert "expected chatml, llama3, or raw" in str(err.value)


@pytest.mark.parametrize("bad_role", ["function", "tool_result", "User", "USER", "", None, 3])
def test_unsupported_role_is_rejected(bad_role):
    with pytest.raises(ChatTemplateError) as err:
        ChatTemplate("chatml").format([{"role": bad_role, "content": "x"}])
    assert "unsupported role" in str(err.value)


def test_supported_roles_match_the_documented_set():
    assert SUPPORTED_ROLES == ("system", "user", "assistant", "tool")


def test_missing_content_defaults_to_empty_string():
    out = ChatTemplate("chatml").format([{"role": "user"}])
    assert out == f"{IM_START}user\n{IM_END}\n{IM_START}assistant\n"


def test_explicit_empty_content_matches_missing_content():
    a = ChatTemplate("chatml").format([{"role": "user", "content": ""}])
    b = ChatTemplate("chatml").format([{"role": "user"}])
    assert a == b


def test_non_string_content_is_rejected():
    for bad in (None, 5, ["x"], {"a": 1}):
        if bad is None:  # None is documented as "absent", not a type error
            continue
        with pytest.raises(ChatTemplateError) as err:
            ChatTemplate("chatml").format([{"role": "user", "content": bad}])
        assert "content must be a string" in str(err.value)


def test_message_must_be_a_mapping():
    for bad in ("hello", ["role", "user"], 7):
        with pytest.raises(ChatTemplateError) as err:
            ChatTemplate("raw").format([bad])
        assert "must be a mapping" in str(err.value)


def test_messages_must_be_a_sequence_container():
    for bad in ("hello", {"role": "user", "content": "x"}, 5):
        with pytest.raises(ChatTemplateError) as err:
            ChatTemplate("chatml").format(bad)
        assert "must be a list or tuple" in str(err.value)


def test_tuple_of_messages_is_accepted():
    conv = tuple(messages(("user", "hi")))
    assert ChatTemplate("chatml").format(conv) == ChatTemplate("chatml").format(list(conv))


def test_content_is_preserved_verbatim_including_unicode_and_newlines():
    text = "  line1\nline2\t\n  héllo 🐝 \u200b  "
    for template in ("chatml", "llama3", "raw"):
        out = ChatTemplate(template).format([{"role": "user", "content": text}])
        assert text in out


def test_very_long_content_is_not_truncated():
    text = "x" * 200_000
    out = ChatTemplate("raw").format([{"role": "user", "content": text}])
    assert out.count("x") == 200_000


def test_consecutive_same_role_messages_are_kept():
    conv = messages(("user", "one"), ("user", "two"))
    out = ChatTemplate("raw").format(conv)
    assert out == "user: one\nuser: two\nassistant: "


def test_multiple_system_messages_are_kept_in_order():
    conv = messages(("system", "a"), ("system", "b"), ("user", "c"))
    out = ChatTemplate("llama3").format(conv)
    assert out.index("a") < out.index("b") < out.index("c")


def test_input_messages_are_not_mutated():
    conv = messages(("user", "hi"))
    before = [dict(m) for m in conv]
    ChatTemplate("chatml").format(conv)
    assert conv == before


def test_template_object_is_callable_and_reusable():
    tpl = ChatTemplate("raw")
    assert tpl(messages(("user", "a"))) == tpl.format(messages(("user", "a")))
    assert tpl.template == "raw"


def test_no_extra_whitespace_is_injected_around_content():
    out = ChatTemplate("llama3").format(messages(("user", "hi")))
    assert out == f"{L3_START}user{L3_END}\n\nhi{L3_EOT}{L3_START}assistant{L3_END}\n\n"


def main() -> int:
    """Run this suite standalone (the sealed-receipt runner executes it directly)."""
    import pytest

    rc = pytest.main([os.path.abspath(__file__), "-q"])
    if rc == 0:
        print("ATLAS-097 PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())

