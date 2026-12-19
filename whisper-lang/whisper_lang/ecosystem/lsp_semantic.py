"""LSP semantic tokens for Whisper prompt, agent, and embedded shader syntax.

The standard Whisper token classifier remains responsible for ordinary code.
This module layers protocol-valid, UTF-16-positioned token kinds over constructs
whose contents intentionally have different languages or editing affordances.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from whisper_lang.frontend.lexer import Token, tokenize
from whisper_lang.lsp.lsp_inlay import (
    SEMANTIC_TOKEN_MODIFIERS as BASE_MODIFIERS,
    SEMANTIC_TOKEN_TYPES as BASE_TYPES,
    semantic_tokens as base_semantic_tokens,
)

SEMANTIC_TOKEN_TYPES = BASE_TYPES + (
    "agent", "agentName", "agentProperty", "agentTool", "prompt", "promptTemplate",
    "shader", "shaderLanguage", "shaderCode",
)
SEMANTIC_TOKEN_MODIFIERS = BASE_MODIFIERS
TYPE_INDEX = {name: index for index, name in enumerate(SEMANTIC_TOKEN_TYPES)}
LEGEND = {"tokenTypes": list(SEMANTIC_TOKEN_TYPES), "tokenModifiers": list(SEMANTIC_TOKEN_MODIFIERS)}


@dataclass(frozen=True, order=True)
class SemanticToken:
    line: int
    character: int
    length: int
    token_type: str
    modifiers: int = 0

    def to_lsp(self) -> dict[str, int]:
        return {"line": self.line, "character": self.character, "length": self.length,
                "tokenType": TYPE_INDEX[self.token_type], "tokenModifiers": self.modifiers}


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _token_position(token: Token, lines: list[str]) -> tuple[int, int]:
    line = token.span.line - 1
    raw = lines[line] if 0 <= line < len(lines) else ""
    prefix = raw[:max(0, token.span.col - 1)]
    return line, _utf16_length(prefix)


def _at(line: int, col0: int, text: str, token_type: str, modifiers: int = 0) -> SemanticToken:
    return SemanticToken(line, col0, _utf16_length(text), token_type, modifiers)


def _shader_tokens(token: Token, source: str, lines: list[str]) -> list[SemanticToken]:
    block = token.lexeme
    header = re.match(r"shader\s+(\w+)\s*\{", block)
    if header is None:
        return []
    line, col0 = _token_position(token, lines)
    emitted = [_at(line, col0, "shader", "shader"),
               _at(line, col0 + _utf16_length(block[:header.start(1)]), header.group(1), "shaderLanguage")]
    body_start = token.span.start + header.end()
    body_end = token.span.end - 1
    source_lines = source.splitlines(keepends=True)
    absolute = 0
    for row, raw in enumerate(source_lines):
        content_end = absolute + len(raw.rstrip("\r\n"))
        start = max(body_start, absolute)
        end = min(body_end, content_end)
        if start < end:
            fragment = source[start:end]
            left = len(fragment) - len(fragment.lstrip())
            right = len(fragment.rstrip())
            if right > left:
                prefix = source[absolute:start + left]
                code = source[start + left:start + right]
                emitted.append(_at(row, _utf16_length(prefix), code, "shaderCode"))
        absolute += len(raw)
    return emitted


def _agent_tokens(tokens: list[Token], index: int, lines: list[str]) -> tuple[list[SemanticToken], int]:
    first = tokens[index]
    if index + 1 >= len(tokens) or tokens[index + 1].kind != "IDENT":
        return [], index + 1
    name = tokens[index + 1]
    line, col = _token_position(first, lines)
    name_line, name_col = _token_position(name, lines)
    result = [_at(line, col, first.lexeme, "agent"), _at(name_line, name_col, name.lexeme, "agentName", 1)]
    cursor = index + 2
    depth = 0
    brace_style = cursor < len(tokens) and tokens[cursor].kind == "{"
    ended = False
    while cursor < len(tokens):
        current = tokens[cursor]
        if brace_style:
            if current.kind == "{":
                depth += 1
            elif current.kind == "}":
                depth -= 1
                if depth == 0:
                    return result, cursor + 1
        elif current.kind == "DEDENT":
            return result, cursor + 1
        if current.lexeme in ("persona", "tools", "memory") and current.kind in ("IDENT", "KEYWORD"):
            row, char = _token_position(current, lines)
            result.append(_at(row, char, current.lexeme, "agentProperty"))
            if current.lexeme == "persona" and cursor + 2 < len(tokens) and tokens[cursor + 2].kind == "STRING":
                literal = tokens[cursor + 2]
                r, c = _token_position(literal, lines)
                result.append(_at(r, c, literal.lexeme, "promptTemplate"))
            if current.lexeme == "tools":
                tool_cursor = cursor + 1
                while tool_cursor < len(tokens) and tokens[tool_cursor].lexeme != "]" and tokens[tool_cursor].kind not in ("DEDENT", "}"):
                    tool = tokens[tool_cursor]
                    if tool.kind == "IDENT":
                        r, c = _token_position(tool, lines)
                        result.append(_at(r, c, tool.lexeme, "agentTool"))
                    tool_cursor += 1
        cursor += 1
    return result, cursor


def semantic_tokens(source: str) -> list[SemanticToken]:
    """Return sorted ordinary plus AI/shader tokens at LSP UTF-16 positions."""
    tokens = tokenize(source)
    lines = source.splitlines()
    special: list[SemanticToken] = []
    replaced: set[tuple[int, int]] = set()
    shader_ranges: list[tuple[int, int]] = []

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "WGSL_BLOCK":
            additions = _shader_tokens(token, source, lines)
            special.extend(additions)
            shader_ranges.append((token.span.start, token.span.end))
            index += 1
            continue
        if token.lexeme == "agent" and index + 1 < len(tokens) and tokens[index + 1].kind == "IDENT":
            additions, after = _agent_tokens(tokens, index, lines)
            special.extend(additions)
            for item in additions:
                replaced.add((item.line, item.character))
            index = max(index + 1, after)
            continue
        if token.lexeme == "prompt" and index + 1 < len(tokens) and tokens[index + 1].kind == "STRING":
            for current, token_type in ((token, "prompt"), (tokens[index + 1], "promptTemplate")):
                row, col = _token_position(current, lines)
                special.append(_at(row, col, current.lexeme, token_type))
                replaced.add((row, col))
            index += 2
            continue
        index += 1

    base = base_semantic_tokens(source)
    for token in base:
        raw_line = lines[token.line] if 0 <= token.line < len(lines) else ""
        cp_character = token.character
        token_text = raw_line[cp_character:cp_character + token.length]
        lsp_character = _utf16_length(raw_line[:cp_character])
        lsp_length = _utf16_length(token_text)
        if (token.line, lsp_character) in replaced:
            continue
        # Embedded WGSL is emitted as source-line spans above; discard any
        # regular token that may overlap those raw-language regions.
        absolute_in_ranges = False
        if 0 <= token.line < len(lines):
            prefix = sum(len(line) + 1 for line in lines[:token.line]) + token.character
            absolute_in_ranges = any(start <= prefix < end for start, end in shader_ranges)
        if absolute_in_ranges:
            continue
        special.append(SemanticToken(token.line, lsp_character, lsp_length,
                                     token.token_type, token.modifiers))
    special.sort(key=lambda item: (item.line, item.character, item.length, item.token_type))
    return special


def encode_semantic_tokens(tokens: Iterable[SemanticToken]) -> list[int]:
    """Encode absolute semantic tokens into LSP's five-integer delta format."""
    ordered = sorted(tokens, key=lambda item: (item.line, item.character))
    data: list[int] = []
    previous_line = 0
    previous_character = 0
    for token in ordered:
        if token.token_type not in TYPE_INDEX or token.line < 0 or token.character < 0 or token.length <= 0:
            raise ValueError("semantic token has invalid type or position")
        delta_line = token.line - previous_line
        delta_character = token.character - previous_character if delta_line == 0 else token.character
        if delta_line < 0 or delta_character < 0:
            raise ValueError("semantic tokens must be ordered by position")
        data.extend((delta_line, delta_character, token.length, TYPE_INDEX[token.token_type], token.modifiers))
        previous_line, previous_character = token.line, token.character
    return data


def decode_semantic_tokens(data: list[int]) -> list[SemanticToken]:
    """Decode and validate the protocol's delta-encoded token array."""
    if len(data) % 5:
        raise ValueError("semantic token data length must be a multiple of five")
    decoded: list[SemanticToken] = []
    line = 0
    character = 0
    for i in range(0, len(data), 5):
        dl, dc, length, type_index, modifiers = data[i:i + 5]
        if any(type(v) is not int or v < 0 for v in (dl, dc, length, type_index, modifiers)) or length == 0 or type_index >= len(SEMANTIC_TOKEN_TYPES):
            raise ValueError("semantic token data contains invalid fields")
        line += dl
        character = character + dc if dl == 0 else dc
        decoded.append(SemanticToken(line, character, length, SEMANTIC_TOKEN_TYPES[type_index], modifiers))
    return decoded


def semantic_tokens_full(source: str) -> dict[str, list[int]]:
    return {"data": encode_semantic_tokens(semantic_tokens(source))}


def main() -> int:
    import pytest
    from pathlib import Path

    tests = Path(__file__).resolve().parents[2] / "tests" / "test_whisp2_120_lsp_semantic.py"
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == pytest.ExitCode.OK:
        print("WHISP2_120_R2_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
