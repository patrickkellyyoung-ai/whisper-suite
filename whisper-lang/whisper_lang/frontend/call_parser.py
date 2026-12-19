"""Calls, named args, member access & optional chaining (?.) parser for Whisper (.wh)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NameNode:
    name: str


@dataclass(frozen=True)
class ValueNode:
    value: Any


@dataclass(frozen=True)
class CallArg:
    name: str | None
    value: Any


@dataclass(frozen=True)
class CallNode:
    callee: Any
    args: list[CallArg]


@dataclass(frozen=True)
class MemberNode:
    target: Any
    attr: str
    optional: bool = False


@dataclass(frozen=True)
class IndexNode:
    target: Any
    index: Any


def _tokenize_postfix(src: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] == "?.":
            tokens.append("?.")
            i += 2
            continue
        if ch in ".()[]=,:":
            tokens.append(ch)
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            tokens.append(src[i:j])
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(src[i:j])
            i = j
            continue
        raise SyntaxError(f"Unexpected character: {ch!r}")
    return tokens


class CallParser:
    """Parse postfix chains: calls, named args, member access, indexing, and ?. optional chaining."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> str | None:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def advance(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_chain(self) -> Any:
        tok = self.advance()
        if tok.isdigit():
            node: Any = ValueNode(int(tok))
        else:
            node = NameNode(tok)

        while (nxt := self.peek()) is not None:
            if nxt in (".", "?."):
                op = self.advance()
                attr = self.advance()
                node = MemberNode(target=node, attr=attr, optional=(op == "?."))
            elif nxt == "(":
                self.advance()
                args: list[CallArg] = []
                while self.peek() != ")":
                    if self.peek(1) == "=":
                        arg_name = self.advance()
                        self.advance()  # '='
                        arg_val = self.parse_chain()
                        args.append(CallArg(name=arg_name, value=arg_val))
                    else:
                        args.append(CallArg(name=None, value=self.parse_chain()))
                    if self.peek() == ",":
                        self.advance()
                self.advance()  # ')'
                node = CallNode(callee=node, args=args)
            elif nxt == "[":
                self.advance()
                idx = self.parse_chain()
                if self.advance() != "]":
                    raise SyntaxError("Expected ']'")
                node = IndexNode(target=node, index=idx)
            else:
                break
        return node


def parse_call_chain(src: str) -> Any:
    return CallParser(_tokenize_postfix(src)).parse_chain()


def main() -> int:
    node = parse_call_chain("user?.profile.get(1, key=items[0])")
    assert isinstance(node, CallNode)
    assert isinstance(node.callee, MemberNode) and node.callee.attr == "get"
    assert isinstance(node.callee.target, MemberNode) and node.callee.target.optional is True
    assert node.args[0].name is None
    assert node.args[1].name == "key" and isinstance(node.args[1].value, IndexNode)
    print("WHISP_013_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
