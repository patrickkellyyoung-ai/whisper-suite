"""Verify deliberate recovery boundaries for invalid AI declarations."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import LexerError
from whisper_lang.frontend.unified_parser import ParseError, ShaderBlock, parse_module, parse_module_recovering


def test_recovers_multiple_agent_blocks_and_preserves_a_valid_shader_and_function():
    source = (
        'agent Broken { tools: [index, index]; persona: "read" }\n'
        'shader wgsl { @compute @workgroup_size(1) fn main() {} }\n'
        'agent Invalid:\n'
        '    memory: none\n'
        '    persona: "read"\n'
        '    persona: "duplicate"\n'
        'fn certain() { return 7 }'
    )
    module, errors = parse_module_recovering(source)
    shader, function = module.items
    assert isinstance(shader, ShaderBlock) and shader.span.line == 2
    assert function.name == "certain" and function.span.line == 7
    assert [(exc.span.line, exc.span.col) for exc in errors] == [(1, 31), (6, 5)]
    assert "Duplicate agent tool" in str(errors[0]) and "Duplicate agent section" in str(errors[1])
    with pytest.raises(ParseError, match="Duplicate agent tool"):
        parse_module(source)


def test_missing_agent_indent_does_not_consume_following_declaration():
    source = "agent Broken:\nfn keep() { return 1 }"
    module, errors = parse_module_recovering(source)
    assert [item.name for item in module.items] == ["keep"]
    (error,) = errors
    assert error.span.line == 2 and "Expected indented agent sections" in str(error)


@pytest.mark.parametrize(("shader_tail", "diagnostic"), [
    ("shader wgsl {\n fn plausible() {}\n", "Unterminated WGSL shader block"),
    ("shader wgsl {\n /* unclosed comment\n }", "Unterminated block comment in WGSL shader"),
])
def test_unclosed_shader_reports_its_tail_without_inventing_whisper_items(shader_tail, diagnostic):
    source = "fn prior() { return 1 }\n" + shader_tail
    module, errors = parse_module_recovering(source)
    assert [item.name for item in module.items] == ["prior"]
    (error,) = errors
    assert (error.span.line, error.span.col) == (2, 1)
    assert source[error.span.start:error.span.end] == shader_tail
    assert diagnostic in str(error)
    with pytest.raises(LexerError, match=diagnostic):
        parse_module(source)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-037-R2 AI ERROR RECOVERY PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
