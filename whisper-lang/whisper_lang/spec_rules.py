"""Whisper (.wh) syntax conventions: keywords, operator precedence, indentation, strings (WHISP-002).

One machine-readable source of truth for the surface syntax, so the lexer, the
Pratt parser, the formatter, the LSP and any editor highlighter read the same
rules instead of each re-deciding them. Everything here is plain data plus a few
small *reference* implementations that make the rules executable and testable:

    KEYWORD_GROUPS / RESERVED_WORDS   the words that can never be identifiers
    OPERATORS                         every operator with level, kind, associativity
    binding_power(symbol, kind)       Pratt (left, right) binding powers from the table
    reference_group(tokens)           fully-parenthesised grouping of an expression
    compute_indent_events(source)     INDENT / DEDENT / SAME per logical line
    parse_fstring_body / decode_escapes   string interpolation + escape grammar
    rules_as_dict() / rules_json() / spec_hash()   the whole spec as data, with a drift hash
    validate_spec(spec)               self-consistency check; [] means unambiguous

Design decisions, stated so nobody has to guess (the blueprint fixes the
philosophy, not these details):

Keywords
    Python-flavoured words with Rust semantics: ``let`` (immutable) / ``var``
    (mutable) bindings, ``fn struct enum trait impl type const``, ``if elif else
    match for in while loop break continue return``, ``import pyimport as pub``,
    ``move mut`` (ownership), ``async await``, the word operators ``and or not``,
    literals ``true false``, receivers ``self Self``. ``Some/None/Ok/Err`` and
    ``Option/Result`` are prelude names, not keywords. A further set is *reserved*
    for future use so that adding a feature never breaks existing programs.

Operators
    Higher level binds tighter. Comparisons and ranges are NON-associative:
    ``a < b < c`` is an error that asks for parentheses, never a silent guess.
    Bitwise operators bind tighter than comparison (the Rust/Python order, not
    C's). ``**`` is right-associative and binds tighter than prefix ``-``, so
    ``-2 ** 2`` is ``-(2 ** 2)`` while ``2 ** -1`` is allowed. ``not`` binds
    looser than comparison (``not a == b`` is ``not (a == b)``). ``await`` is a
    prefix operator looser than call/field/``?``. Assignment is a statement, not
    an expression, so there is no ``if a = b`` trap.

Indentation
    Blocks are opened by a trailing ``:`` and are indented exactly 4 spaces per
    level. Tabs in leading whitespace are an error (no "invisible" differences).
    Blank and comment-only lines are ignored; lines inside an open bracket,
    after a trailing backslash, or inside a triple-quoted string are
    continuations whose indentation is ignored.

Strings
    ``"..."`` is plain; ``f"..."`` interpolates ``{expr}`` and ``{expr:spec}``;
    ``r"..."`` is raw; a triple-double-quoted string may span lines. ``{{`` and ``}}`` are literal
    braces. Escapes: ``\\n \\t \\r \\0 \\\\ \\" \\xHH \\u{H..H}``; anything else is an error.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

SPEC_VERSION = "0.1"
FILE_EXTENSION = ".wh"
INDENT_UNIT = 4
MAX_INDENT_DEPTH = 64


class SyntaxRuleError(ValueError):
    """A violation of the syntax rules, with a stable code and (when known) a position."""

    def __init__(self, code: str, message: str, line: Optional[int] = None, col: Optional[int] = None) -> None:
        where = f" (line {line}" + (f", col {col}" if col is not None else "") + ")" if line is not None else ""
        super().__init__(f"{code}: {message}{where}")
        self.code, self.message, self.line, self.col = code, message, line, col


ERROR_CODES: Dict[str, str] = {
    "E0101": "tab character in indentation (use 4 spaces)",
    "E0102": "indentation depth exceeds the maximum",
    "E0103": "indentation must be a multiple of 4 spaces",
    "E0104": "unexpected indent",
    "E0105": "expected an indented block after ':'",
    "E0201": "operator cannot be chained; add parentheses",
    "E0202": "unexpected token in expression",
    "E0203": "unbalanced parentheses",
    "E0301": "unterminated '{' in interpolated string",
    "E0302": "single '}' in interpolated string (write '}}' for a literal brace)",
    "E0303": "empty expression in interpolation",
    "E0304": "invalid escape sequence",
    "E0305": "unterminated string",
    "E0306": "unterminated expression string inside interpolation",
    "E0307": "braces are not allowed in a format spec",
}

# --------------------------------------------------------------------------- keywords

KEYWORD_GROUPS: Dict[str, Tuple[str, ...]] = {
    "declaration": ("let", "var", "fn", "struct", "enum", "trait", "impl", "type", "const"),
    "control": ("if", "elif", "else", "match", "for", "in", "while", "loop", "break", "continue", "return"),
    "module": ("import", "pyimport", "as", "pub"),
    "ownership": ("move", "mut"),
    "async": ("async", "await"),
    "word_operator": ("and", "or", "not"),
    "literal": ("true", "false"),
    "receiver": ("self", "Self"),
}
WORD_OPERATORS = KEYWORD_GROUPS["word_operator"]
RESERVED_WORDS: Tuple[str, ...] = ("catch", "defer", "do", "dyn", "extern", "goto", "lambda", "macro", "static",
                                   "super", "throw", "try", "typeof", "union", "unsafe", "where", "with", "yield")
WILDCARD = "_"          # a pattern token, never an identifier
PRELUDE_NAMES = ("Option", "Result", "Some", "None", "Ok", "Err")   # ordinary identifiers, deliberately not keywords


def all_keywords() -> List[str]:
    return [w for group in KEYWORD_GROUPS.values() for w in group]


def is_keyword(word: str) -> bool:
    return word in set(all_keywords())


def is_reserved(word: str) -> bool:
    return word in RESERVED_WORDS


def is_identifier(name: str) -> bool:
    """A legal user identifier: valid Unicode identifier, not a keyword, not reserved, not the wildcard."""
    return (isinstance(name, str) and name != WILDCARD and name.isidentifier()
            and not is_keyword(name) and not is_reserved(name))


# --------------------------------------------------------------------------- operators

@dataclass(frozen=True)
class OperatorRule:
    symbol: str
    kind: str       # prefix | infix | postfix | call | index
    level: int      # higher binds tighter
    assoc: str      # left | right | none
    name: str


def _ops(level: int, assoc: str, kind: str, name: str, *symbols: str) -> List[OperatorRule]:
    return [OperatorRule(s, kind, level, assoc, name) for s in symbols]


OPERATORS: Tuple[OperatorRule, ...] = tuple(
    _ops(1, "none", "infix", "range", "..", "..=")
    + _ops(2, "left", "infix", "logical_or", "or")
    + _ops(3, "left", "infix", "logical_and", "and")
    + _ops(4, "right", "prefix", "logical_not", "not")
    + _ops(5, "none", "infix", "comparison", "==", "!=", "<", "<=", ">", ">=")
    + _ops(6, "left", "infix", "bit_or", "|")
    + _ops(7, "left", "infix", "bit_xor", "^")
    + _ops(8, "left", "infix", "bit_and", "&")
    + _ops(9, "left", "infix", "shift", "<<", ">>")
    + _ops(10, "left", "infix", "additive", "+", "-")
    + _ops(11, "left", "infix", "multiplicative", "*", "/", "//", "%")
    + _ops(12, "right", "prefix", "unary", "-", "~", "&", "&mut", "*", "await")
    + _ops(13, "right", "infix", "power", "**")
    + _ops(14, "left", "infix", "member", ".")
    + _ops(14, "left", "postfix", "try", "?")
    + _ops(14, "left", "call", "call", "(")
    + _ops(14, "left", "index", "index", "[")
)
ASSIGNMENT_OPERATORS = ("=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", "&=", "|=", "^=", "<<=", ">>=")  # statements only
_BP_SCALE = 10


def _rule(symbol: str, kind: str) -> OperatorRule:
    for r in OPERATORS:
        if r.symbol == symbol and r.kind == kind:
            return r
    raise SyntaxRuleError("E0202", f"{symbol!r} is not a {kind} operator")


def binding_power(symbol: str, kind: str) -> Tuple[Optional[int], Optional[int]]:
    """Pratt ``(left, right)`` binding powers; ``None`` where a side does not exist.

    infix left-assoc ``(b, b+1)``, right-assoc ``(b+1, b)``, non-assoc ``(b, b+1)`` (the parser rejects the
    chain); prefix ``(None, b)``; postfix/call/index ``(b, None)``.
    """
    r = _rule(symbol, kind)
    b = r.level * _BP_SCALE
    if kind == "prefix":
        return None, b
    if kind in ("postfix", "call", "index"):
        return b, None
    return (b + 1, b) if r.assoc == "right" else (b, b + 1)


def _tokens_of_kind(kind: str) -> set:
    return {r.symbol for r in OPERATORS if r.kind == kind}


def reference_group(tokens: Sequence[str]) -> str:
    """Fully parenthesised S-expression of an operator expression, using only the table above.

    Atoms are any token that is not an operator or parenthesis. Supports prefix, infix, postfix ``?``,
    member ``.`` and explicit ``( )`` grouping; calls and indexing are the parser's job and are rejected here.
    Non-associative operators (comparisons, ranges) raise ``E0201`` when chained.
    """
    prefixes, infixes, postfixes = _tokens_of_kind("prefix"), _tokens_of_kind("infix"), _tokens_of_kind("postfix")
    toks = list(tokens)
    pos = 0

    def peek() -> Optional[str]:
        return toks[pos] if pos < len(toks) else None

    def expr(min_bp: int) -> str:
        nonlocal pos
        tok = peek()
        if tok is None:
            raise SyntaxRuleError("E0202", "expression ended where an operand was expected")
        pos += 1
        if tok == "(":
            left = expr(0)
            if peek() != ")":
                raise SyntaxRuleError("E0203", "missing ')'")
            pos += 1
        elif tok in prefixes:
            _, rbp = binding_power(tok, "prefix")
            left = f"({tok} {expr(rbp)})"
        elif tok in infixes or tok in postfixes or tok == ")":
            raise SyntaxRuleError("E0202", f"unexpected {tok!r}; an operand was expected")
        else:
            left = tok
        last_nonassoc: Optional[int] = None
        while True:
            op = peek()
            if op is None or op == ")":
                break
            if op in postfixes:
                lbp, _ = binding_power(op, "postfix")
                if lbp < min_bp:
                    break
                pos += 1
                left = f"({op} {left})"
                last_nonassoc = None
                continue
            if op not in infixes:
                raise SyntaxRuleError("E0202", f"unexpected {op!r}")
            rule = _rule(op, "infix")
            lbp, rbp = binding_power(op, "infix")
            if lbp < min_bp:
                break
            if rule.assoc == "none" and last_nonassoc == rule.level:
                raise SyntaxRuleError("E0201", f"{op!r} cannot be chained; add parentheses")
            pos += 1
            right = expr(rbp)
            left = f"({op} {left} {right})"
            last_nonassoc = rule.level if rule.assoc == "none" else None
        return left

    out = expr(0)
    if pos != len(toks):
        raise SyntaxRuleError("E0203" if toks[pos] == ")" else "E0202", f"unexpected {toks[pos]!r}")
    return out


# --------------------------------------------------------------------------- indentation

@dataclass(frozen=True)
class IndentEvent:
    line: int       # 1-based
    kind: str       # INDENT | DEDENT | SAME
    depth: int      # indentation level after this line (0 = top level)


def _scan_code(line: str, in_triple: bool) -> Tuple[int, bool, bool]:
    """Scan one physical line: returns (bracket delta, still inside a triple-quoted string, ends with ':').

    Brackets inside strings and comments do not count. Only ``"`` strings exist in Whisper.
    """
    depth, i, n, last_sig = 0, 0, len(line), ""
    while i < n:
        if in_triple:
            j = line.find('"""', i)
            if j < 0:
                return depth, True, False
            i, in_triple = j + 3, False
            last_sig = '"'
            continue
        c = line[i]
        if line.startswith('"""', i):
            in_triple, i = True, i + 3
            continue
        if c == '"':
            i += 1
            while i < n and line[i] != '"':
                i += 2 if line[i] == "\\" else 1
            i += 1
            last_sig = '"'
            continue
        if c == "#":
            break
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if not c.isspace():
            last_sig = c
        i += 1
    return depth, in_triple, last_sig == ":"


def compute_indent_events(source: str) -> List[IndentEvent]:
    """INDENT/DEDENT/SAME for each logical line, enforcing the indentation rules (raises ``SyntaxRuleError``)."""
    events: List[IndentEvent] = []
    level = 0
    brackets = 0
    in_triple = False
    after_backslash = False
    expect_block = False
    for number, raw in enumerate(source.splitlines(), start=1):
        line = raw.rstrip("\r\n")
        continuation = brackets > 0 or in_triple or after_backslash
        stripped = line.strip()
        if not continuation and (not stripped or stripped.startswith("#")):
            continue                                             # blank and comment-only lines carry no indentation
        if not continuation:
            lead = line[: len(line) - len(line.lstrip(" \t"))]
            if "\t" in lead:
                raise SyntaxRuleError("E0101", ERROR_CODES["E0101"], number, lead.index("\t") + 1)
            width = len(lead)
            if width % INDENT_UNIT:
                raise SyntaxRuleError("E0103", ERROR_CODES["E0103"], number)
            depth = width // INDENT_UNIT
            if depth > MAX_INDENT_DEPTH:
                raise SyntaxRuleError("E0102", ERROR_CODES["E0102"], number)
            if expect_block and depth != level + 1:
                raise SyntaxRuleError("E0105", ERROR_CODES["E0105"], number)
            if depth > level and (not expect_block or depth != level + 1):
                raise SyntaxRuleError("E0104", ERROR_CODES["E0104"], number)
            kind = "INDENT" if depth > level else "DEDENT" if depth < level else "SAME"
            events.append(IndentEvent(number, kind, depth))
            level = depth
            expect_block = False
        delta, in_triple, ends_colon = _scan_code(line, in_triple)
        brackets = max(0, brackets + delta)
        after_backslash = line.rstrip().endswith("\\") and not in_triple
        if not continuation or brackets == 0 and not in_triple:
            if brackets == 0 and not in_triple and not after_backslash:
                expect_block = ends_colon
    if expect_block:
        raise SyntaxRuleError("E0105", ERROR_CODES["E0105"], len(source.splitlines()))
    return events


# --------------------------------------------------------------------------- strings

STRING_FORMS: Tuple[Dict[str, Any], ...] = (
    {"name": "plain", "prefix": "", "delimiter": '"', "escapes": True, "interpolation": False, "multiline": False},
    {"name": "interpolated", "prefix": "f", "delimiter": '"', "escapes": True, "interpolation": True, "multiline": False},
    {"name": "raw", "prefix": "r", "delimiter": '"', "escapes": False, "interpolation": False, "multiline": False},
    {"name": "plain_multiline", "prefix": "", "delimiter": '"""', "escapes": True, "interpolation": False, "multiline": True},
    {"name": "interpolated_multiline", "prefix": "f", "delimiter": '"""', "escapes": True, "interpolation": True,
     "multiline": True},
    {"name": "raw_multiline", "prefix": "r", "delimiter": '"""', "escapes": False, "interpolation": False,
     "multiline": True},
)
SIMPLE_ESCAPES: Dict[str, str] = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"'}
INTERPOLATION = {"open": "{", "close": "}", "escaped_open": "{{", "escaped_close": "}}", "format_spec_separator": ":"}


@dataclass(frozen=True)
class Literal:
    text: str


@dataclass(frozen=True)
class Interp:
    expr: str
    spec: Optional[str] = None


def _escape(body: str, i: int, line: int) -> Tuple[str, int]:
    """Decode one escape starting at ``body[i] == '\\'``; returns (text, next index)."""
    if i + 1 >= len(body):
        raise SyntaxRuleError("E0304", "dangling backslash", line)
    c = body[i + 1]
    if c in SIMPLE_ESCAPES:
        return SIMPLE_ESCAPES[c], i + 2
    if c == "x":
        digits = body[i + 2:i + 4]
        if len(digits) != 2 or not re.fullmatch(r"[0-9a-fA-F]{2}", digits):
            raise SyntaxRuleError("E0304", "\\x needs exactly two hex digits", line)
        return chr(int(digits, 16)), i + 4
    if c == "u":
        m = re.match(r"\{([0-9a-fA-F]{1,6})\}", body[i + 2:])
        if not m:
            raise SyntaxRuleError("E0304", "\\u needs {1-6 hex digits}", line)
        cp = int(m.group(1), 16)
        if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
            raise SyntaxRuleError("E0304", f"\\u{{{m.group(1)}}} is not a Unicode scalar value", line)
        return chr(cp), i + 2 + m.end()
    raise SyntaxRuleError("E0304", f"unknown escape '\\{c}'", line)


def decode_escapes(body: str) -> str:
    """Decode the escapes of a plain (non-raw, non-interpolated) string body."""
    out, i = [], 0
    while i < len(body):
        if body[i] == "\\":
            text, i = _escape(body, i, 1)
            out.append(text)
        else:
            out.append(body[i])
            i += 1
    return "".join(out)


def _scan_expression(body: str, start: int) -> Tuple[str, Optional[str], int]:
    """From just after a '{', return (expr source, format spec, index after the closing '}')."""
    depth, i, n = 0, start, len(body)
    spec_at: Optional[int] = None
    while i < n:
        c = body[i]
        if c == '"':                                              # a nested string literal inside the expression
            i += 1
            while i < n and body[i] != '"':
                i += 2 if body[i] == "\\" else 1
            if i >= n:
                raise SyntaxRuleError("E0306", ERROR_CODES["E0306"])
            i += 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "}":
            if depth == 0:
                end = spec_at if spec_at is not None else i
                expr = body[start:end].strip()
                spec = body[spec_at + 1:i] if spec_at is not None else None
                if not expr:
                    raise SyntaxRuleError("E0303", ERROR_CODES["E0303"])
                if spec is not None and ("{" in spec or "}" in spec):
                    raise SyntaxRuleError("E0307", ERROR_CODES["E0307"])
                return expr, spec, i + 1
            depth -= 1
        elif c == ":" and depth == 0 and spec_at is None:
            spec_at = i
        elif c == "{" and spec_at is not None:
            raise SyntaxRuleError("E0307", ERROR_CODES["E0307"])
        i += 1
    raise SyntaxRuleError("E0301", ERROR_CODES["E0301"])


def parse_fstring_body(body: str) -> List[Any]:
    """Segments (``Literal`` / ``Interp``) of an interpolated string body, escapes already decoded."""
    segments: List[Any] = []
    buf: List[str] = []

    def flush() -> None:
        if buf:
            segments.append(Literal("".join(buf)))
            buf.clear()

    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == "\\":
            text, i = _escape(body, i, 1)
            buf.append(text)
        elif c == "{":
            if body.startswith("{{", i):
                buf.append("{")
                i += 2
                continue
            flush()
            expr, spec, i = _scan_expression(body, i + 1)
            segments.append(Interp(expr, spec))
        elif c == "}":
            if body.startswith("}}", i):
                buf.append("}")
                i += 2
                continue
            raise SyntaxRuleError("E0302", ERROR_CODES["E0302"])
        else:
            buf.append(c)
            i += 1
    flush()
    return segments


# --------------------------------------------------------------------------- literals

_DEC = r"(?:0|[1-9](?:_?[0-9])*)"
LITERAL_PATTERNS: Dict[str, str] = {
    "int": rf"(?:0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|0[bB][01](?:_?[01])*|0[oO][0-7](?:_?[0-7])*|{_DEC})",
    "float": rf"(?:{_DEC}\.[0-9](?:_?[0-9])*(?:[eE][+-]?[0-9](?:_?[0-9])*)?|{_DEC}[eE][+-]?[0-9](?:_?[0-9])*)",
}
COMMENTS = {"line": "#", "doc": "##"}


def classify_number(text: str) -> Optional[str]:
    """``'int'``, ``'float'`` or ``None`` for a complete numeric literal."""
    for kind in ("int", "float"):
        if re.fullmatch(LITERAL_PATTERNS[kind], text):
            return kind
    return None


# --------------------------------------------------------------------------- the whole spec as data

def rules_as_dict() -> Dict[str, Any]:
    """Every rule as plain JSON-able data (what editors, the LSP and the formatter consume)."""
    return {
        "spec_version": SPEC_VERSION,
        "file_extension": FILE_EXTENSION,
        "keywords": {group: list(words) for group, words in KEYWORD_GROUPS.items()},
        "reserved": list(RESERVED_WORDS),
        "wildcard": WILDCARD,
        "prelude_names": list(PRELUDE_NAMES),
        "operators": [{"symbol": r.symbol, "kind": r.kind, "level": r.level, "assoc": r.assoc, "name": r.name,
                       "binding_power": list(binding_power(r.symbol, r.kind))} for r in OPERATORS],
        "assignment_operators": list(ASSIGNMENT_OPERATORS),
        "indentation": {"unit_spaces": INDENT_UNIT, "tabs_allowed": False, "max_depth": MAX_INDENT_DEPTH,
                        "block_opener": ":", "ignored_lines": ["blank", "comment_only"],
                        "continuation": ["open_bracket", "trailing_backslash", "triple_quoted_string"]},
        "strings": {"forms": [dict(f) for f in STRING_FORMS], "escapes": dict(SIMPLE_ESCAPES),
                    "numeric_escapes": ["\\xHH", "\\u{H..H}"], "interpolation": dict(INTERPOLATION)},
        "literals": dict(LITERAL_PATTERNS),
        "comments": dict(COMMENTS),
        "error_codes": dict(ERROR_CODES),
    }


def rules_json() -> str:
    """Canonical JSON of the spec (sorted keys, no whitespace): stable bytes for hashing and diffing."""
    return json.dumps(rules_as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def spec_hash() -> str:
    """SHA-256 of the canonical spec: any change to any rule changes this, so drift cannot go unnoticed."""
    return hashlib.sha256(rules_json().encode("utf-8")).hexdigest()


def validate_spec(spec: Optional[Dict[str, Any]] = None) -> List[str]:
    """Self-consistency problems of a spec dict (default: the live one). An empty list means unambiguous."""
    s = spec if spec is not None else rules_as_dict()
    problems: List[str] = []

    words = [w for g in s["keywords"].values() for w in g]
    for w in sorted({w for w in words if words.count(w) > 1}):
        problems.append(f"keyword {w!r} is listed more than once")
    reserved = s["reserved"]
    for w in sorted({w for w in reserved if reserved.count(w) > 1}):
        problems.append(f"reserved word {w!r} is listed more than once")
    for w in sorted(set(words) & set(reserved)):
        problems.append(f"{w!r} is both a keyword and reserved")
    for w in words + reserved:
        if not (isinstance(w, str) and w.isidentifier() and w != s["wildcard"]):
            problems.append(f"{w!r} is not a valid word")
        elif w != w.lower() and w != "Self":
            problems.append(f"{w!r} must be lowercase")
    for w in s["prelude_names"]:
        if w in words or w in reserved:
            problems.append(f"prelude name {w!r} must not be a keyword or reserved")
    for w in s["keywords"].get("word_operator", []):
        if not any(o["symbol"] == w for o in s["operators"]):
            problems.append(f"word operator {w!r} has no precedence entry")

    ops = s["operators"]
    seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_level: Dict[Tuple[int, str], set] = {}
    for o in ops:
        key = (o["symbol"], o["kind"])
        if key in seen:
            problems.append(f"operator {o['symbol']!r} ({o['kind']}) appears more than once")
        seen[key] = o
        if o["assoc"] not in ("left", "right", "none"):
            problems.append(f"operator {o['symbol']!r} has invalid associativity {o['assoc']!r}")
        if not isinstance(o["level"], int) or isinstance(o["level"], bool) or o["level"] < 1:
            problems.append(f"operator {o['symbol']!r} has invalid level {o['level']!r}")
            continue
        by_level.setdefault((o["level"], o["kind"]), set()).add(o["assoc"])
        lbp, rbp = o["binding_power"]
        if o["kind"] == "infix":
            if lbp is None or rbp is None or lbp == rbp:
                problems.append(f"infix {o['symbol']!r} needs distinct left/right binding powers")
            elif o["assoc"] == "right" and not lbp > rbp:
                problems.append(f"right-associative {o['symbol']!r} must have left > right binding power")
            elif o["assoc"] in ("left", "none") and not lbp < rbp:
                problems.append(f"{o['assoc']}-associative {o['symbol']!r} must have left < right binding power")
        if o["kind"] == "prefix" and (lbp is not None or rbp is None):
            problems.append(f"prefix {o['symbol']!r} must have only a right binding power")
        if o["kind"] in ("postfix", "call", "index") and (rbp is not None or lbp is None):
            problems.append(f"{o['kind']} {o['symbol']!r} must have only a left binding power")
    for (level, kind), assocs in sorted(by_level.items()):
        if len(assocs) > 1:
            problems.append(f"level {level} ({kind}) mixes associativities {sorted(assocs)}: ambiguous")
    levels = sorted({o["level"] for o in ops})
    if levels and levels != list(range(1, len(levels) + 1)):
        problems.append(f"precedence levels are not contiguous from 1: {levels}")

    ind = s["indentation"]
    if not isinstance(ind["unit_spaces"], int) or isinstance(ind["unit_spaces"], bool) or ind["unit_spaces"] < 1:
        problems.append("indentation unit must be a positive integer")
    if ind["tabs_allowed"] is not False:
        problems.append("tabs in indentation must be forbidden (they are invisible and ambiguous)")
    escapes = s["strings"]["escapes"]
    if any(not (isinstance(k, str) and len(k) == 1) for k in escapes):
        problems.append("simple escape keys must be single characters")
    codes = list(s["error_codes"])
    for c in codes:
        if not re.fullmatch(r"E\d{4}", c):
            problems.append(f"error code {c!r} is not of the form E0000")
    return problems


def main() -> int:
    problems = validate_spec()
    checks = [
        ("spec is self-consistent", not problems),
        ("a + b * c groups by precedence", reference_group("a + b * c".split()) == "(+ a (* b c))"),
        ("a ** b ** c is right-associative", reference_group("a ** b ** c".split()) == "(** a (** b c))"),
        ("chained comparison is rejected", _raises("a < b < c".split())),
        ("tabs in indentation are rejected", _raises_indent("if x:\n\ty\n")),
        ("f-string segments", parse_fstring_body("n={n:>4}!") == [Literal("n="), Interp("n", ">4"), Literal("!")]),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    for p in problems:
        print(f"  problem: {p}")
    ok = all(ok for _, ok in checks)
    print("WHISP002_SPEC_RULES_OK" if ok else "WHISP002_SPEC_RULES_FAIL")
    return 0 if ok else 1


def _raises(tokens: Sequence[str]) -> bool:
    try:
        reference_group(tokens)
    except SyntaxRuleError as exc:
        return exc.code == "E0201"
    return False


def _raises_indent(source: str) -> bool:
    try:
        compute_indent_events(source)
    except SyntaxRuleError as exc:
        return exc.code == "E0101"
    return False


if __name__ == "__main__":
    raise SystemExit(main())
