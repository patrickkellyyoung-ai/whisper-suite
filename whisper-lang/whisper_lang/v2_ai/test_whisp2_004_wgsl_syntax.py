import pytest

from whisper_lang.frontend.lexer import LexerError
from whisper_lang.frontend.unified_parser import FnDecl, ShaderBlock, parse_module


def test_module_shader_keeps_verbatim_wgsl_and_exact_spans():
    code = (
        "\r\n\t// unmatched } and apostrophe: don't parse as Whisper\r\n"
        "\t/* { /* nested } */ { */\r\n"
        "\t@compute @workgroup_size(1) fn main() { if (true) { } }\r\n"
    )
    block = "shader\twgsl {" + code + "}"
    source = "fn pre() { return 1 }\n" + block + "\r\nfn post():\n    return 2\n"
    before, shader, after = parse_module(source).items
    assert isinstance(before, FnDecl) and isinstance(after, FnDecl)
    assert isinstance(shader, ShaderBlock) and shader.code == code
    assert source[shader.span.start:shader.span.end] == block
    assert (shader.span.line, shader.span.col) == (2, 1)
    assert (after.span.line, after.span.col) == (7, 1)


@pytest.mark.parametrize(("broken", "error"), [
    ("shader wgsl { fn main() {}", "Unterminated WGSL shader block"),
    ("shader wgsl { /* { */ /* }", "Unterminated block comment"),
])
def test_unterminated_shader_reports_opening_location(broken, error):
    with pytest.raises(LexerError, match=error) as failure:
        parse_module("fn pre() { return 1 }\n" + broken)
    assert (failure.value.line, failure.value.col) == (2, 1)


def test_shader_remains_an_ordinary_identifier_outside_contextual_header():
    (function,) = parse_module("fn echo(shader: int) { return shader }").items
    assert function.params[0].name == "shader"
    assert function.body.body[0].value.ident == "shader"
