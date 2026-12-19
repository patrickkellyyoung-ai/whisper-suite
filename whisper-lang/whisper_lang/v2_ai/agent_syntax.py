"""Parse declarative Whisper agent configuration without invoking any tools."""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import Span, Token


@dataclass(frozen=True)
class AgentSpec:
    name: str
    persona: str
    tools: tuple[str, ...] = ()
    memory: str | None = None


class AgentSyntaxError(SyntaxError):
    def __init__(self, message: str, span: Span) -> None:
        self.span = span
        super().__init__(message)


def parse_agent_tokens(tokens: Sequence[Token], offset: int) -> tuple[AgentSpec, int]:
    """Parse one agent declaration and return the first index after its block."""
    cursor = offset

    def current() -> Token:
        return tokens[cursor]

    def take() -> Token:
        nonlocal cursor
        token = current()
        if token.kind == "EOF":
            raise AgentSyntaxError("Unterminated agent declaration", token.span)
        cursor += 1
        return token

    def expect(word: str) -> Token:
        token = current()
        if token.lexeme != word:
            raise AgentSyntaxError(f"Expected {word!r} in agent declaration", token.span)
        return take()

    def identifier() -> Token:
        token = current()
        if token.kind != "IDENT":
            raise AgentSyntaxError("Expected an agent identifier", token.span)
        return take()

    def skip_newlines() -> None:
        while current().kind == "NEWLINE":
            take()

    expect("agent")
    name = identifier()
    brace_block = current().lexeme == "{"
    if brace_block:
        expect("{")
    else:
        expect(":")
        skip_newlines()
        if current().kind != "INDENT":
            raise AgentSyntaxError("Expected indented agent sections", current().span)
        take()
    end_kind = "}" if brace_block else "DEDENT"

    fields: set[str] = set()
    persona: str | None = None
    tools: list[str] = []
    memory: str | None = None
    skip_newlines()
    while current().kind != end_kind:
        field = take()
        if field.lexeme not in {"persona", "memory", "tools"}:
            raise AgentSyntaxError(f"Unknown agent section {field.lexeme!r}", field.span)
        if field.lexeme in fields:
            raise AgentSyntaxError(f"Duplicate agent section {field.lexeme!r}", field.span)
        fields.add(field.lexeme)
        expect(":")
        if field.lexeme == "persona":
            literal = current()
            if literal.kind != "STRING":
                raise AgentSyntaxError("Agent persona must be a quoted string", literal.span)
            take()
            try:
                persona = ast.literal_eval(literal.lexeme)
            except (ValueError, SyntaxError) as exc:
                raise AgentSyntaxError("Invalid agent persona string", literal.span) from exc
            if not isinstance(persona, str) or not persona.strip():
                raise AgentSyntaxError("Agent persona must be nonempty", literal.span)
        elif field.lexeme == "memory":
            if current().lexeme == "none":
                take()
            else:
                memory = identifier().lexeme
        else:
            expect("[")
            names: set[str] = set()
            while current().lexeme != "]":
                first = identifier()
                path = [first.lexeme]
                while current().lexeme == ".":
                    take()
                    path.append(identifier().lexeme)
                tool = ".".join(path)
                if tool in names:
                    raise AgentSyntaxError(f"Duplicate agent tool {tool!r}", first.span)
                tools.append(tool)
                names.add(tool)
                if current().lexeme == "]":
                    break
                expect(",")
            expect("]")

        if current().kind == end_kind:
            break
        if current().lexeme in (",", ";"):
            take()
        elif current().kind != "NEWLINE" and current().kind != "EOF":
            raise AgentSyntaxError("Expected a separator between agent sections", current().span)
        skip_newlines()
    take()
    if persona is None:
        raise AgentSyntaxError("Agent declaration requires a persona", name.span)
    return AgentSpec(name.lexeme, persona, tuple(tools), memory), cursor


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_011_agent_syntax.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-011-R2 AGENT SYNTAX PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
