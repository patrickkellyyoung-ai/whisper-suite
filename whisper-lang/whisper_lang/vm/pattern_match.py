"""WHISP-204: pattern matching for the Whisper VM.

Pattern kinds (all nestable):

* wildcard ``_``; binding ``x``; as-pattern ``n @ 1..10``
* literals ``42``, ``-3``, ``2.5``, ``"s"``, ``true`` - type-strict (``1`` never matches ``1.0``)
* ranges ``1..5`` (exclusive), ``1..=5`` (inclusive), open ``10..``, ``..=9``, ``..9`` - on ints, floats, strings
* ``Some(p)`` / ``None``; ``Ok(p)`` / ``Err(p)``
* enum variants with payloads ``Shape::Circle(r)`` / ``Circle(r)`` / unit ``Color::Red``
* struct destructuring ``Point { x, y: 0 }`` and ``Point { x, .. }``
* list patterns ``[a, b]``, ``[first, ..]``, ``[.., last]``, ``[a, ..rest, z]``
* or-patterns ``1 | 2 | 3`` (every alternative must bind the same names)
* ``if`` guards on arms; a failing guard falls through to the next arm and leaks no bindings.

Semantics worth stating: a struct pattern without ``..`` must name exactly the value's fields; an enum
pattern must match the payload arity; a pattern of the wrong *type* simply does not match (it is not an
error). If no arm matches, ``match_value`` raises ``WhisperRuntimeError('MatchError', ...)``.

Guards are written in Whisper's operators (``&&``, ``||``, ``!``) or Python's and are evaluated by a small
whitelisted expression evaluator over the arm's bindings - no ``eval`` of arbitrary code.
"""
from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.vm import values as V  # noqa: E402
from whisper_lang.vm.errors import WhisperRuntimeError  # noqa: E402


class PatternError(ValueError):
    """Malformed pattern or arm (reported when the pattern is built/parsed, never at match time)."""


# ------------------------------------------------------------------ pattern nodes
@dataclass(frozen=True)
class Wildcard:
    pass


@dataclass(frozen=True)
class Bind:
    name: str
    sub: Optional[object] = None  # `name @ sub`


@dataclass(frozen=True)
class Literal:
    value: object  # a VM Int/Float/Str/Bool


@dataclass(frozen=True)
class Range:
    lo: Optional[object]
    hi: Optional[object]
    inclusive: bool = False


@dataclass(frozen=True)
class SomePat:
    inner: object


@dataclass(frozen=True)
class NonePat:
    pass


@dataclass(frozen=True)
class OkPat:
    inner: object


@dataclass(frozen=True)
class ErrPat:
    inner: object


@dataclass(frozen=True)
class EnumPat:
    variant: str
    args: tuple = ()
    type_name: Optional[str] = None
    rest: bool = False  # `Rect(..)`, `Rect(a, ..)`, `Rect(.., z)`: payload may be longer than the listed patterns
    after: tuple = ()  # patterns after the `..`


@dataclass(frozen=True)
class StructPat:
    fields: tuple  # ((field_name, pattern), ...)
    name: Optional[str] = None
    rest: bool = False


@dataclass(frozen=True)
class ListPat:
    before: tuple = ()
    after: tuple = ()
    has_rest: bool = False
    rest_name: Optional[str] = None  # None for `..`


@dataclass(frozen=True)
class OrPat:
    alts: tuple


def _num_like(v) -> bool:
    return isinstance(v, (V.Int, V.Float))


def _rank(v):
    return v.n if _num_like(v) else v.text


def bound_names(p) -> list:
    """Names a pattern binds, in order (duplicates preserved so callers can detect them)."""
    if isinstance(p, Bind):
        return [p.name] + (bound_names(p.sub) if p.sub is not None else [])
    if isinstance(p, (SomePat, OkPat, ErrPat)):
        return bound_names(p.inner)
    if isinstance(p, EnumPat):
        return [n for a in p.args + p.after for n in bound_names(a)]
    if isinstance(p, StructPat):
        return [n for _, sp in p.fields for n in bound_names(sp)]
    if isinstance(p, ListPat):
        out = [n for a in p.before for n in bound_names(a)] + [n for a in p.after for n in bound_names(a)]
        return out + ([p.rest_name] if p.rest_name else [])
    if isinstance(p, OrPat):
        return bound_names(p.alts[0])
    return []


def validate(p) -> None:
    """Static checks: duplicate bindings, or-pattern binding agreement, well-formed ranges."""
    names = bound_names(p)
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise PatternError(f"name(s) bound more than once in one pattern: {dup}")
    _validate_node(p)


def _validate_node(p) -> None:
    if isinstance(p, OrPat):
        if len(p.alts) < 2:
            raise PatternError("an or-pattern needs at least two alternatives")
        sets = [sorted(bound_names(a)) for a in p.alts]
        if any(s != sets[0] for s in sets):
            raise PatternError(f"every alternative of an or-pattern must bind the same names, got {sets}")
        for a in p.alts:
            _validate_node(a)
    elif isinstance(p, Range):
        if p.lo is None and p.hi is None:
            raise PatternError("a range pattern needs at least one bound")
        for b in (p.lo, p.hi):
            if b is not None and not isinstance(b, (V.Int, V.Float, V.Str)):
                raise PatternError(f"range bounds must be int, float or str literals, got {b!r}")
        if p.lo is not None and p.hi is not None:
            if type(p.lo) is not type(p.hi):
                raise PatternError("range bounds must have the same type")
            lo, hi = _rank(p.lo), _rank(p.hi)
            if lo > hi or (lo == hi and not p.inclusive):
                raise PatternError(f"empty range {lo!r}..{'=' if p.inclusive else ''}{hi!r}")
    elif isinstance(p, Bind) and p.sub is not None:
        _validate_node(p.sub)
    elif isinstance(p, (SomePat, OkPat, ErrPat)):
        _validate_node(p.inner)
    elif isinstance(p, EnumPat):
        if p.after and not p.rest:
            raise PatternError("patterns after `..` need the `..`")
        for a in p.args + p.after:
            _validate_node(a)
    elif isinstance(p, StructPat):
        fn = [f for f, _ in p.fields]
        if len(fn) != len(set(fn)):
            raise PatternError(f"field named twice in a struct pattern: {fn}")
        for _, sp in p.fields:
            _validate_node(sp)
    elif isinstance(p, ListPat):
        for a in p.before + p.after:
            _validate_node(a)
        if p.rest_name and not p.has_rest:
            raise PatternError("a rest binding needs `..`")
    elif isinstance(p, Literal) and not isinstance(p.value, (V.Int, V.Float, V.Str, V.Bool)):
        raise PatternError(f"unsupported literal {p.value!r}")
    elif not isinstance(p, (Wildcard, Bind, Literal, NonePat, Range)):
        raise PatternError(f"not a pattern: {p!r}")


def is_irrefutable(p) -> bool:
    """True if the pattern matches every value (so any later arm is unreachable)."""
    if isinstance(p, Wildcard):
        return True
    if isinstance(p, Bind):
        return p.sub is None or is_irrefutable(p.sub)
    if isinstance(p, OrPat):
        return any(is_irrefutable(a) for a in p.alts)
    if isinstance(p, ListPat):
        return p.has_rest and not p.before and not p.after
    return False


# ------------------------------------------------------------------ matching
def _range_matches(p: Range, v) -> bool:
    bound = p.lo if p.lo is not None else p.hi
    if _num_like(bound):
        if type(v) is not type(bound):
            return False
        x = v.n
    elif isinstance(bound, V.Str):
        if not isinstance(v, V.Str):
            return False
        x = v.text
    else:
        return False
    if p.lo is not None and x < _rank(p.lo):
        return False
    if p.hi is not None:
        hi = _rank(p.hi)
        if x > hi or (x == hi and not p.inclusive):
            return False
    return True


def match_pattern(p, v, env: dict) -> bool:
    """Match ``v`` against ``p``, adding bindings to ``env``. On failure ``env`` may hold partial
    bindings - callers use a scratch dict (``match_value`` does)."""
    if isinstance(p, Wildcard):
        return True
    if isinstance(p, Bind):
        if p.sub is not None and not match_pattern(p.sub, v, env):
            return False
        env[p.name] = v
        return True
    if isinstance(p, Literal):
        return type(p.value) is type(v) and p.value == v
    if isinstance(p, Range):
        return _range_matches(p, v)
    if isinstance(p, NonePat):
        return isinstance(v, V.Option) and v.value is None
    if isinstance(p, SomePat):
        return isinstance(v, V.Option) and v.value is not None and match_pattern(p.inner, v.value, env)
    if isinstance(p, OkPat):
        return isinstance(v, V.Result) and v.ok and match_pattern(p.inner, v.value, env)
    if isinstance(p, ErrPat):
        return isinstance(v, V.Result) and not v.ok and match_pattern(p.inner, v.value, env)
    if isinstance(p, EnumPat):
        if not isinstance(v, V.Enum) or v.variant != p.variant:
            return False
        if p.type_name is not None and v.type_name != p.type_name:
            return False
        n, na = len(p.args), len(p.after)
        if p.rest:
            if len(v.payload) < n + na:
                return False
        elif len(v.payload) != n:
            return False
        if not all(match_pattern(a, x, env) for a, x in zip(p.args, v.payload[:n])):
            return False
        tail = v.payload[len(v.payload) - na:] if na else ()
        return all(match_pattern(a, x, env) for a, x in zip(p.after, tail))
    if isinstance(p, StructPat):
        if not isinstance(v, V.Struct) or (p.name is not None and v.name != p.name):
            return False
        have = dict(v.fields)
        if not p.rest and set(have) != {f for f, _ in p.fields}:
            return False
        return all(f in have and match_pattern(sp, have[f], env) for f, sp in p.fields)
    if isinstance(p, ListPat):
        if not isinstance(v, V.List):
            return False
        items, nb, na = v.items, len(p.before), len(p.after)
        if p.has_rest:
            if len(items) < nb + na:
                return False
        elif len(items) != nb + na:
            return False
        if not all(match_pattern(a, x, env) for a, x in zip(p.before, items[:nb])):
            return False
        tail = items[len(items) - na:] if na else ()
        if not all(match_pattern(a, x, env) for a, x in zip(p.after, tail)):
            return False
        if p.rest_name:
            env[p.rest_name] = V.List(tuple(items[nb:len(items) - na]))
        return True
    if isinstance(p, OrPat):
        for alt in p.alts:
            scratch: dict = {}
            if match_pattern(alt, v, scratch):
                env.update(scratch)
                return True
        return False
    raise PatternError(f"not a pattern: {p!r}")


# ------------------------------------------------------------------ guards
_CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b, ast.Div: lambda a, b: a / b}


def _py(v):
    if isinstance(v, (V.Int, V.Float, V.Bool)):
        return v.n
    if isinstance(v, V.Str):
        return v.text
    return v


def _to_python_guard(text: str) -> str:
    t = re.sub(r"&&", " and ", text)
    t = re.sub(r"\|\|", " or ", t)
    t = re.sub(r"!(?!=)", " not ", t)
    return t.strip().replace("true", "True").replace("false", "False")


class Guard:
    """A compiled ``if`` guard. ``Guard('x > 0 && y < 10')(env)`` -> bool."""

    def __init__(self, text: str):
        try:
            self.tree = ast.parse(_to_python_guard(text), mode="eval").body
        except SyntaxError as exc:
            raise PatternError(f"invalid guard {text!r}: {exc.msg}") from exc
        self.text = text
        self._check(self.tree)

    def _check(self, n) -> None:
        ok = (ast.BoolOp, ast.UnaryOp, ast.Compare, ast.BinOp, ast.Name, ast.Constant, ast.Call, ast.Load,
              ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd)
        if not isinstance(n, ok) and type(n) not in _CMP and type(n) not in _BIN:
            raise PatternError(f"guard {self.text!r} uses unsupported syntax: {type(n).__name__}")
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id == "len" and len(n.args) == 1 and not n.keywords):
            raise PatternError(f"guard {self.text!r}: only len(x) may be called")
        for c in ast.iter_child_nodes(n):
            self._check(c)

    def names(self) -> set:
        return {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name) and n.id != "len"}

    def _ev(self, n, env):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise PatternError(f"guard {self.text!r} uses unbound name {n.id!r}")
            return _py(env[n.id])
        if isinstance(n, ast.BoolOp):
            vals = (self._ev(v, env) for v in n.values)
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.UnaryOp):
            x = self._ev(n.operand, env)
            return (not x) if isinstance(n.op, ast.Not) else (-x if isinstance(n.op, ast.USub) else +x)
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](self._ev(n.left, env), self._ev(n.right, env))
        if isinstance(n, ast.Compare):
            left = self._ev(n.left, env)
            for op, comp in zip(n.ops, n.comparators):
                right = self._ev(comp, env)
                if not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.Call):
            arg = env.get(n.args[0].id) if isinstance(n.args[0], ast.Name) else None
            if not isinstance(arg, (V.List, V.Str)):
                raise PatternError(f"guard {self.text!r}: len() needs a list or string binding")
            return len(arg.items) if isinstance(arg, V.List) else len(arg.text)
        raise PatternError(f"unsupported guard node {type(n).__name__}")

    def __call__(self, env: dict) -> bool:
        try:
            r = self._ev(self.tree, env)
        except TypeError as exc:
            raise WhisperRuntimeError("TypeError", f"guard {self.text!r}: {exc}") from exc
        except ZeroDivisionError:
            raise WhisperRuntimeError("ArithmeticError", f"guard {self.text!r}: division by zero") from None
        if not isinstance(r, bool):
            raise PatternError(f"guard {self.text!r} must evaluate to a bool, got {type(r).__name__}")
        return r


# ------------------------------------------------------------------ arms + match
@dataclass
class Arm:
    pattern: object
    guard: Optional[Callable[[dict], bool]] = None
    body: Optional[Callable[[dict], object]] = None
    label: str = ""

    def __post_init__(self) -> None:
        validate(self.pattern)
        if isinstance(self.guard, str):
            self.guard = Guard(self.guard)
        if isinstance(self.guard, Guard):
            unbound = self.guard.names() - set(bound_names(self.pattern))
            if unbound:
                raise PatternError(f"guard {self.guard.text!r} uses names the pattern does not bind: {sorted(unbound)}")

    @classmethod
    def from_text(cls, pattern: str, guard: Optional[str] = None, body: Optional[Callable] = None, label: str = "") -> "Arm":
        return cls(parse_pattern(pattern), guard, body, label or pattern)


@dataclass
class MatchResult:
    index: int
    bindings: dict
    value: object = None


def match_value(value, arms: list, *, run_body: bool = True) -> MatchResult:
    """Try ``arms`` top to bottom; first whose pattern matches (and guard holds) wins."""
    for i, arm in enumerate(arms):
        env: dict = {}
        if not match_pattern(arm.pattern, value, env):
            continue
        if arm.guard is not None and not arm.guard(env):
            continue
        result = arm.body(env) if (run_body and arm.body is not None) else None
        return MatchResult(i, dict(env), result)
    raise WhisperRuntimeError("MatchError", f"no match arm matched {value.format() if hasattr(value, 'format') else value!r}")


def unreachable_arms(arms: list) -> list:
    """Indexes of arms that can never run because an earlier *unguarded* irrefutable arm catches everything."""
    out, dead = [], False
    for i, a in enumerate(arms):
        if dead:
            out.append(i)
        elif a.guard is None and is_irrefutable(a.pattern):
            dead = True
    return out


# ------------------------------------------------------------------ text parser
_TOKEN = re.compile(r"""\s*(?:(?P<float>-?\d+\.\d+(?:[eE][+-]?\d+)?)|(?P<int>-?\d+)|(?P<str>"(?:[^"\\]|\\.)*")|"""
                    r"""(?P<id>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>\.\.=|\.\.|::|[|@(){}\[\],:]))""")


def _tokenize(text: str) -> list:
    pos, out = 0, []
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise PatternError(f"unexpected character {text[pos:].lstrip()[:1]!r} in pattern {text!r}")
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, text: str):
        self.text, self.toks, self.i = text, _tokenize(text), 0

    def peek(self, k=0):
        return self.toks[self.i + k] if self.i + k < len(self.toks) else (None, None)

    def eat(self, val=None):
        kind, v = self.peek()
        if kind is None or (val is not None and v != val):
            raise PatternError(f"expected {val!r} but found {v!r} in pattern {self.text!r}")
        self.i += 1
        return kind, v

    def at(self, val):
        return self.peek()[1] == val and self.peek()[0] in ("op", "id")

    def parse(self):
        if not self.toks:
            raise PatternError("empty pattern")
        p = self.pattern()
        if self.i != len(self.toks):
            raise PatternError(f"unexpected {self.peek()[1]!r} in pattern {self.text!r}")
        return p

    def pattern(self):
        alts = [self.alt()]
        while self.at("|"):
            self.eat("|")
            alts.append(self.alt())
        return alts[0] if len(alts) == 1 else OrPat(tuple(alts))

    def alt(self):
        kind, v = self.peek()
        if kind == "id" and self.peek(1) == ("op", "@"):
            self.eat()
            self.eat("@")
            return Bind(v, self.primary())
        return self.primary()

    def literal(self):
        kind, v = self.eat()
        if kind == "int":
            return V.Int(int(v))
        if kind == "float":
            return V.Float(float(v))
        if kind == "str":
            return V.Str(bytes(v[1:-1], "utf-8").decode("unicode_escape"))
        if kind == "id" and v in ("true", "false"):
            return V.Bool(v == "true")
        raise PatternError(f"expected a literal, found {v!r} in pattern {self.text!r}")

    def primary(self):
        kind, v = self.peek()
        if kind in ("int", "float", "str") or (kind == "id" and v in ("true", "false")):
            lit = self.literal()
            if self.at("..") or self.at("..="):
                op = self.eat()[1]
                hi = self.literal() if self.peek()[0] in ("int", "float", "str") else None
                return Range(lit, hi, op == "..=")
            return Literal(lit)
        if kind == "op" and v in ("..", "..="):
            self.eat()
            return Range(None, self.literal(), v == "..=")
        if kind == "op" and v == "(":
            self.eat("(")
            p = self.pattern()
            self.eat(")")
            return p
        if kind == "op" and v == "[":
            return self.list_pattern()
        if kind == "id":
            return self.name_pattern()
        raise PatternError(f"unexpected {v!r} in pattern {self.text!r}")

    def name_pattern(self):
        _, name = self.eat()
        if name == "_":
            return Wildcard()
        lname = name.lower()
        if lname == "none" and not self.at("("):
            return NonePat()
        if lname in ("some", "ok", "err", "error") and self.at("("):
            self.eat("(")
            inner = self.pattern()
            self.eat(")")
            return {"some": SomePat, "ok": OkPat, "err": ErrPat, "error": ErrPat}[lname](inner)
        type_name = None
        if self.at("::"):
            self.eat("::")
            type_name, name = name, self.eat()[1]
        if self.at("{"):
            return self.struct_pattern(name if type_name is None else f"{type_name}::{name}")
        if self.at("("):
            self.eat("(")
            before, after, rest = [], [], False
            while not self.at(")"):
                if self.at(".."):
                    if rest:
                        raise PatternError("only one `..` allowed in a variant pattern")
                    self.eat("..")
                    rest = True
                else:
                    (after if rest else before).append(self.pattern())
                if self.at(","):
                    self.eat(",")
                elif not self.at(")"):
                    raise PatternError(f"expected ',' or ')' in variant pattern {self.text!r}")
            self.eat(")")
            return EnumPat(name, tuple(before), type_name, rest, tuple(after))
        if type_name is not None or name[0].isupper():
            return EnumPat(name, (), type_name)
        return Bind(name)

    def struct_pattern(self, name):
        self.eat("{")
        fields, rest = [], False
        while not self.at("}"):
            if self.at(".."):
                self.eat("..")
                rest = True
                break
            _, f = self.eat()
            if self.at(":"):
                self.eat(":")
                fields.append((f, self.pattern()))
            else:
                fields.append((f, Bind(f)))
            if self.at(","):
                self.eat(",")
            elif not self.at("}"):
                raise PatternError(f"expected ',' or '}}' in struct pattern {self.text!r}")
        self.eat("}")
        return StructPat(tuple(fields), name, rest)

    def list_pattern(self):
        self.eat("[")
        before, after, has_rest, rest_name = [], [], False, None
        while not self.at("]"):
            if self.at(".."):
                if has_rest:
                    raise PatternError("only one `..` allowed in a list pattern")
                self.eat("..")
                has_rest = True
                if self.peek()[0] == "id" and not self.at(","):
                    rest_name = self.eat()[1]
            else:
                (after if has_rest else before).append(self.pattern())
            if self.at(","):
                self.eat(",")
            elif not self.at("]"):
                raise PatternError(f"expected ',' or ']' in list pattern {self.text!r}")
        self.eat("]")
        return ListPat(tuple(before), tuple(after), has_rest, rest_name)


def parse_pattern(text: str):
    """Parse pattern text into a validated pattern tree."""
    p = _Parser(text).parse()
    validate(p)
    return p


def main() -> None:
    arms = [Arm.from_text("Ok(Some(n @ 1..=9))", "n % 2 == 0", lambda e: f"even digit {e['n'].n}"),
            Arm.from_text("Ok(Some(n))", None, lambda e: "some"), Arm.from_text("Ok(None)", None, lambda e: "none"),
            Arm.from_text("Err(_)", None, lambda e: "err")]
    r = match_value(V.Result(True, V.Option(V.Int(4))), arms)
    assert r.value == "even digit 4" and r.index == 0
    print("WHISP-204_OK")


if __name__ == "__main__":
    main()
