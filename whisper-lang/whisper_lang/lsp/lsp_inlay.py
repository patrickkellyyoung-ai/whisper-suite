"""WHISP-611: LSP v2 inlay type hints and semantic token highlighting.

The module is IDE-independent: it consumes Whisper (.wh) source text, reuses the
real frontend lexer for spans, and emits protocol-shaped payloads that any LSP
client can forward verbatim:

* :func:`semantic_tokens` -- classified tokens with 0-based LSP positions.
* :func:`encode_semantic_tokens` -- delta-encoded ``data`` array per the LSP
  ``textDocument/semanticTokens/full`` specification.
* :func:`decode_semantic_tokens` -- inverse of the encoder (used by round-trip
  checks and by clients that want absolute positions back).
* :func:`inlay_hints` -- inferred type hints for ``let`` bindings and function
  return types, plus parameter-name hints for calls to functions declared in the
  same document.

Nothing here is stubbed: every hint and every token comes from lexing the given
source and walking real token spans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from whisper_lang.frontend.lexer import LexerError, Token, tokenize

__all__ = [
    "SEMANTIC_TOKEN_TYPES",
    "SEMANTIC_TOKEN_MODIFIERS",
    "LEGEND",
    "SemanticToken",
    "InlayHint",
    "FnSignature",
    "InlayError",
    "semantic_tokens",
    "encode_semantic_tokens",
    "decode_semantic_tokens",
    "inlay_hints",
    "analyze",
    "WhisperInlayLsp",
]

# --------------------------------------------------------------------------- #
# Legend (LSP semantic-token legend; indices are derived, never hard-coded)
# --------------------------------------------------------------------------- #

SEMANTIC_TOKEN_TYPES: Tuple[str, ...] = (
    "namespace",
    "type",
    "class",
    "enum",
    "interface",
    "struct",
    "typeParameter",
    "parameter",
    "variable",
    "property",
    "enumMember",
    "event",
    "function",
    "method",
    "macro",
    "keyword",
    "modifier",
    "comment",
    "string",
    "number",
    "regexp",
    "operator",
    "decorator",
)

SEMANTIC_TOKEN_MODIFIERS: Tuple[str, ...] = (
    "declaration",
    "definition",
    "readonly",
    "static",
    "deprecated",
    "abstract",
    "async",
    "modification",
    "documentation",
    "defaultLibrary",
)

LEGEND: Dict[str, List[str]] = {
    "tokenTypes": list(SEMANTIC_TOKEN_TYPES),
    "tokenModifiers": list(SEMANTIC_TOKEN_MODIFIERS),
}

TYPE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(SEMANTIC_TOKEN_TYPES)}
MODIFIER_BITS: Dict[str, int] = {
    name: 1 << i for i, name in enumerate(SEMANTIC_TOKEN_MODIFIERS)
}


def _modbits(*names: str) -> int:
    bits = 0
    for name in names:
        bits |= MODIFIER_BITS[name]
    return bits


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class InlayError(ValueError):
    """Raised when a document cannot be analysed (wraps lexer failures)."""


# --------------------------------------------------------------------------- #
# Result records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SemanticToken:
    """A classified token at a 0-based LSP position."""

    line: int
    character: int
    length: int
    token_type: str
    modifiers: int = 0

    @property
    def type_index(self) -> int:
        return TYPE_INDEX[self.token_type]


@dataclass(frozen=True)
class InlayHint:
    """An LSP inlay hint (kind 1 == type, kind 2 == parameter)."""

    line: int
    character: int
    label: str
    kind: int
    padding_left: bool = False
    padding_right: bool = False

    def to_lsp(self) -> Dict[str, object]:
        return {
            "position": {"line": self.line, "character": self.character},
            "label": self.label,
            "kind": self.kind,
            "paddingLeft": self.padding_left,
            "paddingRight": self.padding_right,
        }


@dataclass(frozen=True)
class FnSignature:
    """A function declared in the analysed document."""

    name: str
    params: Tuple[Tuple[str, Optional[str]], ...]
    return_type: Optional[str]
    line: int


@dataclass(frozen=True)
class Analysis:
    """Everything derived from one document."""

    semantic: Tuple[SemanticToken, ...]
    hints: Tuple[InlayHint, ...]
    functions: Dict[str, FnSignature]
    types: Tuple[str, ...]


# --------------------------------------------------------------------------- #
# Lexing helpers
# --------------------------------------------------------------------------- #

_PUNCT = set("()[]{},.:;=+-*/%<>!&|^~@?")


def _lex(source: str) -> List[Token]:
    try:
        return tokenize(source)
    except LexerError as exc:  # pragma: no cover - surfaced through InlayError
        raise InlayError(str(exc)) from exc


def _logical_lines(tokens: Sequence[Token]) -> List[List[Token]]:
    """Group tokens into logical lines; INDENT/DEDENT stay attached as markers."""
    lines: List[List[Token]] = []
    current: List[Token] = []
    for tok in tokens:
        if tok.kind in ("INDENT", "DEDENT"):
            current.append(tok)
            continue
        if tok.kind in ("NEWLINE", "EOF"):
            if current:
                lines.append(current)
                current = []
            continue
        current.append(tok)
    if current:
        lines.append(current)
    return lines


def _strip_markers(line: Sequence[Token]) -> List[Token]:
    return [t for t in line if t.kind not in ("INDENT", "DEDENT")]


def _depth_delta(line: Sequence[Token]) -> int:
    delta = 0
    for tok in line:
        if tok.kind == "INDENT":
            delta += 1
        elif tok.kind == "DEDENT":
            delta -= 1
    return delta


def _lexeme(tok: Token) -> str:
    return tok.lexeme


def _is_ident(tok: Token) -> bool:
    return tok.kind == "IDENT"


def _is_punct(tok: Token) -> bool:
    return tok.kind in _PUNCT or tok.kind in ("->", "=>", "==", "!=", "<=", ">=")


def _split_top_level(tokens: Sequence[Token], sep: str = ",") -> List[List[Token]]:
    """Split on ``sep`` while respecting bracket nesting."""
    out: List[List[Token]] = []
    cur: List[Token] = []
    depth = 0
    for tok in tokens:
        if tok.kind in ("(", "[", "{"):
            depth += 1
        elif tok.kind in (")", "]", "}"):
            depth = max(0, depth - 1)
        if depth == 0 and _lexeme(tok) == sep:
            out.append(cur)
            cur = []
            continue
        cur.append(tok)
    if cur:
        out.append(cur)
    return out


def _find_top_level(tokens: Sequence[Token], lexemes: Iterable[str]) -> int:
    """Index of the first top-level token whose lexeme is in ``lexemes``."""
    wanted = set(lexemes)
    depth = 0
    for idx, tok in enumerate(tokens):
        if tok.kind in ("(", "[", "{"):
            depth += 1
        elif tok.kind in (")", "]", "}"):
            depth = max(0, depth - 1)
        if depth == 0 and _lexeme(tok) in wanted:
            return idx
    return -1


def _matching_close(tokens: Sequence[Token], open_idx: int) -> int:
    """Index of the bracket closing ``tokens[open_idx]`` (or -1)."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    opener = tokens[open_idx].kind
    closer = pairs[opener]
    depth = 0
    for idx in range(open_idx, len(tokens)):
        kind = tokens[idx].kind
        if kind == opener:
            depth += 1
        elif kind == closer:
            depth -= 1
            if depth == 0:
                return idx
    return -1


# --------------------------------------------------------------------------- #
# Expression type inference
# --------------------------------------------------------------------------- #

_BUILTIN_RETURNS = {
    "len": "i64",
    "str": "str",
    "int": "i64",
    "float": "f64",
    "bool": "bool",
    "print": "none",
    "range": "list",
    "abs": None,
    "min": None,
    "max": None,
}

_NUMERIC = {"i64", "f64", "int"}
_COMPARISONS = {"==", "!=", "<", ">", "<=", ">="}
_ARITH = {"+", "-", "*", "/", "%", "**"}


def _normalise_type(raw: str) -> str:
    name = raw.strip()
    alias = {"int": "i64", "float": "f64", "Double": "f64", "Int": "i64"}
    return alias.get(name, name)


def _infer_expr(
    tokens: Sequence[Token],
    env: Dict[str, str],
    funcs: Dict[str, FnSignature],
) -> Optional[str]:
    """Best-effort static type of an expression token sequence (None == unknown)."""
    toks = [t for t in tokens if t.kind not in ("INDENT", "DEDENT")]
    if not toks:
        return None

    # Strip a single redundant paren group: ( expr )
    if toks[0].kind == "(" and _matching_close(toks, 0) == len(toks) - 1:
        return _infer_expr(toks[1:-1], env, funcs)

    # Lowest-precedence binary operators first.
    for level in (("or",), ("and",), _COMPARISONS, {"+", "-"}, {"*", "/", "%", "**"}):
        idx = _find_top_level(toks, level)
        if idx > 0 and idx < len(toks) - 1:
            left = _infer_expr(toks[:idx], env, funcs)
            right = _infer_expr(toks[idx + 1 :], env, funcs)
            op = _lexeme(toks[idx])
            if op in _COMPARISONS:
                return "bool"
            if op == "or" or op == "and":
                return left if left == right else "bool"
            if op == "+" and left == "str" and right == "str":
                return "str"
            if left in _NUMERIC and right in _NUMERIC:
                return "f64" if "f64" in (left, right) else "i64"
            return None

    head = toks[0]
    kind = head.kind

    if kind == "NUMBER":
        return "f64" if "." in head.lexeme else "i64"
    if kind == "STRING":
        return "str"
    if kind == "KEYWORD" and head.lexeme in ("true", "false"):
        return "bool"
    if kind == "KEYWORD" and head.lexeme in ("none", "None"):
        return "none"
    if kind == "[":
        close = _matching_close(toks, 0)
        inner = toks[1:close] if close > 0 else toks[1:]
        parts = _split_top_level(inner) if inner else []
        elem = _infer_expr(parts[0], env, funcs) if parts else None
        return f"list[{elem}]" if elem else "list"

    # Unary operators.
    if kind == "-" or (kind == "KEYWORD" and head.lexeme == "not"):
        return _infer_expr(toks[1:], env, funcs)

    # Call: IDENT '(' args ')'
    if _is_ident(head) and len(toks) > 1 and toks[1].kind == "(":
        name = head.lexeme
        if name in funcs:
            return funcs[name].return_type
        builtin = _BUILTIN_RETURNS.get(name, "__missing__")
        if builtin != "__missing__":
            return builtin
        return None

    # Index access: base '[' ...
    if _is_ident(head) and len(toks) > 1 and toks[1].kind == "[":
        base = env.get(head.lexeme, "")
        if base.startswith("list[") and base.endswith("]"):
            return _normalise_type(base[5:-1])
        return None

    # Attribute access: base '.' field
    dot = _find_top_level(toks, {"."})
    if dot == 1 and _is_ident(head):
        return None

    if _is_ident(head):
        return env.get(head.lexeme)
    return None


# --------------------------------------------------------------------------- #
# Signature / declaration collection
# --------------------------------------------------------------------------- #

_MODIFIERS = {"pub", "async", "static", "const"}


def _parse_params(tokens: Sequence[Token]) -> Tuple[Tuple[str, Optional[str]], ...]:
    params: List[Tuple[str, Optional[str]]] = []
    for part in _split_top_level(tokens):
        clean = [t for t in part if t.kind not in ("INDENT", "DEDENT")]
        if not clean:
            continue
        # Skip a possible receiver / decorator-ish prefix (e.g. "mut self").
        name_idx = next((i for i, t in enumerate(clean) if _is_ident(t)), -1)
        if name_idx < 0:
            continue
        name = clean[name_idx].lexeme
        ann: Optional[str] = None
        if name_idx + 1 < len(clean) and clean[name_idx + 1].kind == ":":
            rest = "".join(t.lexeme for t in clean[name_idx + 2 :])
            if rest:
                ann = _normalise_type(rest)
        params.append((name, ann))
    return tuple(params)


def _collect_functions(lines: Sequence[Sequence[Token]]) -> Dict[str, FnSignature]:
    funcs: Dict[str, FnSignature] = {}
    for line in lines:
        toks = _strip_markers(line)
        fn_idx = next(
            (i for i, t in enumerate(toks) if t.kind == "KEYWORD" and t.lexeme == "fn"),
            -1,
        )
        if fn_idx < 0 or fn_idx + 1 >= len(toks) or not _is_ident(toks[fn_idx + 1]):
            continue
        name_tok = toks[fn_idx + 1]
        open_idx = next(
            (i for i in range(fn_idx + 2, len(toks)) if toks[i].kind == "("), -1
        )
        if open_idx < 0:
            continue
        close_idx = _matching_close(toks, open_idx)
        if close_idx < 0:
            continue
        params = _parse_params(toks[open_idx + 1 : close_idx])
        ret: Optional[str] = None
        assign_idx = _find_top_level(toks[close_idx + 1 :], {"->", ":"})
        if assign_idx >= 0:
            tail = toks[close_idx + 1 + assign_idx :]
            if tail[0].kind == "->":
                pieces: List[str] = []
                for tok in tail[1:]:
                    if tok.kind == ":":
                        break
                    pieces.append(tok.lexeme)
                ret = "".join(pieces) or None
                if ret:
                    ret = _normalise_type(ret)
        funcs[name_tok.lexeme] = FnSignature(
            name=name_tok.lexeme,
            params=params,
            return_type=ret,
            line=name_tok.span.line - 1,
        )
    return funcs


def _collect_types(lines: Sequence[Sequence[Token]]) -> Tuple[str, ...]:
    found: List[str] = []
    for line in lines:
        toks = _strip_markers(line)
        for idx, tok in enumerate(toks[:-1]):
            if tok.kind != "KEYWORD" or tok.lexeme not in ("struct", "enum", "trait"):
                continue
            nxt = toks[idx + 1]
            if _is_ident(nxt) and nxt.lexeme not in found:
                found.append(nxt.lexeme)
    return tuple(found)


# --------------------------------------------------------------------------- #
# Semantic tokens
# --------------------------------------------------------------------------- #


def _comment_spans(source: str) -> List[Tuple[int, int, int, bool]]:
    """(line, col0, length, is_doc) for comments outside string literals."""
    spans: List[Tuple[int, int, int, bool]] = []
    for lineno, raw in enumerate(source.splitlines()):
        quote: Optional[str] = None
        idx = 0
        while idx < len(raw):
            ch = raw[idx]
            if quote:
                if ch == "\\":
                    idx += 2
                    continue
                if ch == quote:
                    quote = None
                idx += 1
                continue
            if ch in ('"', "'"):
                quote = ch
                idx += 1
                continue
            if ch == "#":
                text = raw[idx:]
                is_doc = text.startswith("##") or text.startswith("#!")
                spans.append((lineno, idx, len(text), is_doc))
                break
            idx += 1
    return spans


def _analyse_document(
    source: str,
) -> Tuple[List[SemanticToken], List[InlayHint], Dict[str, FnSignature], Tuple[str, ...]]:
    tokens = _lex(source)
    lines = _logical_lines(tokens)
    funcs = _collect_functions(lines)
    type_names = _collect_types(lines)
    type_set = set(type_names)

    # Struct/enum field names declared at the top of an indented body.
    field_names = set()
    for line in lines:
        toks = _strip_markers(line)
        if len(toks) >= 3 and _is_ident(toks[0]) and toks[1].kind == ":":
            field_names.add(toks[0].lexeme)

    semantic: List[SemanticToken] = []
    hints: List[InlayHint] = []
    env: Dict[str, str] = {}
    depth = 0
    fn_stack: List[Dict[str, object]] = []

    def emit(tok: Token, token_type: str, mods: int = 0) -> None:
        semantic.append(
            SemanticToken(
                line=tok.span.line - 1,
                character=tok.span.col - 1,
                length=len(tok.lexeme),
                token_type=token_type,
                modifiers=mods,
            )
        )

    def hint(tok: Token, label: str, kind: int, after: bool, pad_left: bool, pad_right: bool) -> None:
        col = tok.span.col - 1 + (len(tok.lexeme) if after else 0)
        hints.append(
            InlayHint(
                line=tok.span.line - 1,
                character=col,
                label=label,
                kind=kind,
                padding_left=pad_left,
                padding_right=pad_right,
            )
        )

    def finish_fn(entry: Dict[str, object]) -> None:
        """Emit an inferred return-type hint for a function leaving scope."""
        rets = entry.get("returns")
        sig = entry.get("sig")
        decl = entry.get("decl")
        if not isinstance(rets, list) or not isinstance(sig, FnSignature):
            return
        if sig.return_type is not None or not rets or len(set(rets)) != 1:
            return
        if not isinstance(decl, list):
            return
        close = next((t for t in decl if t.kind == ")"), None)
        if close is not None:
            hint(close, f": {rets[0]}", 1, True, False, False)

    for line in lines:
        delta = _depth_delta(line)
        depth += delta
        while fn_stack and depth < int(fn_stack[-1]["body_depth"]):
            finish_fn(fn_stack.pop())

        toks = _strip_markers(line)
        if not toks:
            continue

        classes: Dict[int, Tuple[str, int]] = {}
        first = toks[0]

        fn_idx = next(
            (i for i, t in enumerate(toks) if t.kind == "KEYWORD" and t.lexeme == "fn"), -1
        )
        decl_idx = next(
            (
                i
                for i, t in enumerate(toks)
                if t.kind == "KEYWORD" and t.lexeme in ("struct", "enum", "trait")
            ),
            -1,
        )

        if fn_idx >= 0 and fn_idx + 1 < len(toks) and _is_ident(toks[fn_idx + 1]):
            name_tok = toks[fn_idx + 1]
            classes[fn_idx + 1] = ("function", _modbits("definition"))
            sig = funcs.get(name_tok.lexeme)
            open_idx = next(
                (i for i in range(fn_idx + 2, len(toks)) if toks[i].kind == "("), -1
            )
            close_idx = _matching_close(toks, open_idx) if open_idx >= 0 else -1
            if close_idx > 0:
                for i in range(open_idx + 1, close_idx):
                    tok = toks[i]
                    if not _is_ident(tok):
                        continue
                    if i - 1 == open_idx or toks[i - 1].kind == ",":
                        classes[i] = ("parameter", _modbits("declaration"))
                    elif toks[i - 1].kind == ":":
                        classes[i] = ("type", 0)
            arrow = next((i for i, t in enumerate(toks) if t.kind == "->"), -1)
            if arrow >= 0:
                for i in range(arrow + 1, len(toks)):
                    if toks[i].kind == ":":
                        break
                    if _is_ident(toks[i]):
                        classes[i] = ("type", 0)
            if sig is not None:
                fn_stack.append(
                    {
                        "name": sig.name,
                        "sig": sig,
                        "decl": toks,
                        "body_depth": depth + 1,
                        "returns": [],
                    }
                )

        elif decl_idx >= 0 and decl_idx + 1 < len(toks) and _is_ident(toks[decl_idx + 1]):
            classes[decl_idx + 1] = (
                "enum" if first.lexeme == "enum" else "struct",
                _modbits("definition"),
            )
            for i in range(decl_idx + 2, len(toks)):
                if _is_ident(toks[i]) and toks[i].lexeme in type_set:
                    classes[i] = ("struct", 0)

        elif first.kind == "KEYWORD" and first.lexeme == "let" and len(toks) > 1 and _is_ident(toks[1]):
            name_tok = toks[1]
            is_mut = len(toks) > 2 and toks[2].lexeme == "mut"
            mods = _modbits("declaration")
            if not is_mut:
                mods |= _modbits("readonly")
            classes[1] = ("variable", mods)

            rel_ann = _find_top_level(toks[2:], {":"})
            rel_eq = _find_top_level(toks[2:], {"="})
            ann_idx = rel_ann + 2 if rel_ann >= 0 else -1
            eq_idx = rel_eq + 2 if rel_eq >= 0 else -1
            annotated = ann_idx >= 0 and (eq_idx < 0 or ann_idx < eq_idx)
            if annotated:
                stop = eq_idx if eq_idx > ann_idx else len(toks)
                ann = _normalise_type("".join(t.lexeme for t in toks[ann_idx + 1 : stop]))
                for i in range(ann_idx + 1, stop):
                    if _is_ident(toks[i]):
                        classes[i] = ("type", 0)
                if ann:
                    env[name_tok.lexeme] = ann
            elif eq_idx >= 0:
                value = toks[eq_idx + 1 :]
                inferred = _infer_expr(value, env, funcs)
                if inferred:
                    env[name_tok.lexeme] = inferred
                    hint(name_tok, f": {inferred}", 1, True, False, False)
                else:
                    env.pop(name_tok.lexeme, None)
                for i in range(eq_idx + 1, len(toks)):
                    if _is_ident(toks[i]) and toks[i].lexeme in type_set:
                        classes[i] = ("struct", 0)
            else:
                env.pop(name_tok.lexeme, None)

        elif first.kind == "KEYWORD" and first.lexeme == "for" and len(toks) > 3 and _is_ident(toks[1]):
            var_tok = toks[1]
            classes[1] = ("variable", _modbits("declaration"))
            rel_colon = _find_top_level(toks[3:], {":"})
            iter_tokens = toks[3 : 3 + rel_colon] if rel_colon >= 0 else toks[3:]
            if iter_tokens and iter_tokens[0].kind == "KEYWORD" and iter_tokens[0].lexeme == "in":
                iter_tokens = iter_tokens[1:]
            elem: Optional[str] = None
            if iter_tokens and iter_tokens[0].lexeme == "range":
                elem = "i64"
            elif iter_tokens:
                inferred = _infer_expr(iter_tokens, env, funcs) or ""
                if inferred.startswith("list[") and inferred.endswith("]"):
                    elem = _normalise_type(inferred[5:-1])
            if elem:
                env[var_tok.lexeme] = elem
                hint(var_tok, f": {elem}", 1, True, False, False)
            else:
                env.pop(var_tok.lexeme, None)
            for i in range(3, len(iter_tokens) + 3):
                if _is_ident(toks[i]) and toks[i].lexeme in type_set:
                    classes[i] = ("struct", 0)

        elif first.kind == "KEYWORD" and first.lexeme == "return" and len(toks) > 1:
            inferred = _infer_expr(toks[1:], env, funcs)
            if inferred and fn_stack:
                rets = fn_stack[-1].get("returns")
                if isinstance(rets, list):
                    rets.append(inferred)

        # Parameter-name hints for calls to functions declared in this document.
        assign = _find_top_level(toks, {"="})
        for i, tok in enumerate(toks):
            if not _is_ident(tok) or tok.lexeme not in funcs:
                continue
            if i + 1 >= len(toks) or toks[i + 1].kind != "(":
                continue
            if i > 0 and toks[i - 1].kind == "KEYWORD" and toks[i - 1].lexeme == "fn":
                continue
            close = _matching_close(toks, i + 1)
            if close < 0:
                continue
            sig = funcs[tok.lexeme]
            for pos, arg in enumerate(_split_top_level(toks[i + 2 : close])):
                if pos >= len(sig.params):
                    break
                clean = [a for a in arg if a.kind not in ("INDENT", "DEDENT")]
                if clean:
                    hint(clean[0], f"{sig.params[pos][0]}:", 2, False, True, True)

        if assign == 1 and _is_ident(toks[0]):
            inferred = _infer_expr(toks[2:], env, funcs)
            if inferred:
                env[toks[0].lexeme] = inferred

        # Single emission pass, one token each.
        for i, tok in enumerate(toks):
            if i in classes:
                emit(tok, *classes[i])
            elif tok.kind == "KEYWORD":
                emit(tok, "keyword", _modbits("modification") if tok.lexeme == "mut" else 0)
            elif tok.kind == "STRING":
                emit(tok, "string")
            elif tok.kind == "NUMBER":
                emit(tok, "number")
            elif _is_punct(tok):
                emit(tok, "operator")
            elif _is_ident(tok):
                prev = toks[i - 1] if i > 0 else None
                if prev is not None and prev.kind == ".":
                    emit(tok, "property")
                elif tok.lexeme in type_set:
                    emit(tok, "struct")
                elif tok.lexeme in funcs:
                    emit(tok, "function")
                elif tok.lexeme in field_names:
                    emit(tok, "property")
                else:
                    emit(tok, "variable")

    while fn_stack:
        finish_fn(fn_stack.pop())

    for lineno, col0, length, is_doc in _comment_spans(source):
        semantic.append(
            SemanticToken(
                line=lineno,
                character=col0,
                length=length,
                token_type="comment",
                modifiers=_modbits("documentation") if is_doc else 0,
            )
        )

    semantic.sort(key=lambda t: (t.line, t.character))
    hints.sort(key=lambda h: (h.line, h.character))
    seen = set()
    unique_hints: List[InlayHint] = []
    for item in hints:
        key = (item.line, item.character, item.label, item.kind)
        if key in seen:
            continue
        seen.add(key)
        unique_hints.append(item)

    return semantic, unique_hints, funcs, type_names


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def semantic_tokens(source: str) -> List[SemanticToken]:
    """Classified semantic tokens for ``source`` (0-based LSP positions)."""
    return _analyse_document(source)[0]


def encode_semantic_tokens(tokens: Sequence[SemanticToken]) -> List[int]:
    """Delta-encode tokens into the LSP ``data`` array (5 ints per token)."""
    ordered = sorted(tokens, key=lambda t: (t.line, t.character))
    data: List[int] = []
    prev_line = 0
    prev_char = 0
    for tok in ordered:
        delta_line = tok.line - prev_line
        delta_char = tok.character - prev_char if delta_line == 0 else tok.character
        data.extend([delta_line, delta_char, tok.length, tok.type_index, tok.modifiers])
        prev_line, prev_char = tok.line, tok.character
    return data


def decode_semantic_tokens(data: Sequence[int]) -> List[SemanticToken]:
    """Inverse of :func:`encode_semantic_tokens`, returning absolute positions."""
    if len(data) % 5 != 0:
        raise InlayError(f"semantic token data length {len(data)} is not a multiple of 5")
    out: List[SemanticToken] = []
    line = 0
    char = 0
    for offset in range(0, len(data), 5):
        delta_line, delta_char, length, type_idx, mods = data[offset : offset + 5]
        line += delta_line
        char = char + delta_char if delta_line == 0 else delta_char
        out.append(SemanticToken(line, char, length, SEMANTIC_TOKEN_TYPES[type_idx], mods))
    return out


def inlay_hints(
    source: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
) -> List[InlayHint]:
    """Inlay hints for ``source``, optionally limited to an inclusive line range."""
    hints = _analyse_document(source)[1]
    if start_line is None and end_line is None:
        return list(hints)
    lo = 0 if start_line is None else start_line
    hi = 10**9 if end_line is None else end_line
    return [h for h in hints if lo <= h.line <= hi]


def analyze(source: str) -> Analysis:
    """Full analysis: semantic tokens, hints, function signatures and types."""
    semantic, hints, funcs, types = _analyse_document(source)
    return Analysis(tuple(semantic), tuple(hints), dict(funcs), types)


class WhisperInlayLsp:
    """Small IDE-facing facade mirroring the LSP request shapes."""

    def __init__(self) -> None:
        self._source = ""

    def did_open(self, source: str) -> Analysis:
        self._source = source
        return analyze(source)

    def semantic_tokens_full(self, source: Optional[str] = None) -> Dict[str, object]:
        src = self._source if source is None else source
        tokens = semantic_tokens(src)
        return {"data": encode_semantic_tokens(tokens)}

    def inlay_hint(self, source: Optional[str] = None) -> List[Dict[str, object]]:
        src = self._source if source is None else source
        return [hint.to_lsp() for hint in inlay_hints(src)]

    def legend(self) -> Dict[str, List[str]]:
        return {"tokenTypes": list(SEMANTIC_TOKEN_TYPES), "tokenModifiers": list(SEMANTIC_TOKEN_MODIFIERS)}


def _demo() -> None:
    src = '''# Demo document for inlay hints
fn add(a: i64, b: i64) -> i64:
    return a + b

fn greet(name: str) -> str:
    return name

fn main():
    let total = add(1, 2)
    let ratio = 3.5 / 2
    let label = "hi" + " there"
    let nums = [1, 2, 3]
    for n in range(4):
        print(n)
    return add(total, 2)
'''
    analysis = analyze(src)
    print("semantic tokens:", len(analysis.semantic))
    print("inlay hints:", len(analysis.hints))
    for hint in analysis.hints:
        print(f"  line {hint.line}: {hint.label!r} (kind {hint.kind})")
    print("types:", analysis.types)
    encoded = encode_semantic_tokens(analysis.semantic)
    assert decode_semantic_tokens(encoded) == list(analysis.semantic)
    print("WHISP-611 PASS")
    assert any(h.label == ": i64" for h in analysis.hints)


if __name__ == "__main__":
    _demo()
