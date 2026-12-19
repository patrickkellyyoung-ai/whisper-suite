import pytest

from whisper_lang.frontend.unified_parser import ParseError, PromptLiteral, parse_module
from whisper_lang.v2_ai.prompt_literals import PromptLiteralError


def _literal(quoted):
    return parse_module(f"fn request() {{ return prompt {quoted} }}").items[0].body.body[0].value


def test_native_literal_renders_exact_text_and_json_values_in_single_pass():
    literal = _literal(r'"{{report}}\n{subject:str}: {count:int}, {enabled:bool}, {rows:json}"')
    assert isinstance(literal, PromptLiteral)
    literal.template.check_types({"subject": "str", "count": "int", "enabled": "bool", "rows": "json"})
    assert literal.template.render({
        "subject": "{count:int}", "count": 12, "enabled": False, "rows": [{"ok": None}],
    }) == '{report}\n{count:int}: 12, false, [{"ok":null}]'


def test_static_and_runtime_types_reject_unbound_and_wrong_values():
    template = _literal('"{score:float}, {score:float}"').template
    value = {"score": 0.25}
    assert template.render(value) == "0.25, 0.25"
    with pytest.raises(PromptLiteralError, match="expects float, got unbound"):
        template.check_types({})
    with pytest.raises(PromptLiteralError, match="expects float, got bool"):
        template.render({"score": True})
    with pytest.raises(PromptLiteralError, match="expects a finite float"):
        template.render({"score": float("inf")})


@pytest.mark.parametrize("bad", [
    '"{user.name:str}"', '"{x!r:str}"', '"{x:str} {x:int}"', '"{unfinished"', '"{missing_type}"',
])
def test_bad_interpolation_reports_source_position(bad):
    with pytest.raises(ParseError) as error:
        _literal(bad)
    assert (error.value.span.line, error.value.span.col) == (1, 30)


def test_prompt_keyword_is_contextual():
    statement = parse_module("fn keep(prompt: str) { return prompt }").items[0].body.body[0]
    assert statement.value.ident == "prompt"
