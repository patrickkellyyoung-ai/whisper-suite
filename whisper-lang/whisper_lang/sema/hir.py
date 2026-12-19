"""Typed semantic AST (HIR) annotator for Whisper (WHISP-046).

Turns a parsed module (the typed AST of ``frontend.ast_nodes``) into HIR: a parallel tree in which every node carries
  * its resolved symbol (names, lets, params, fns, structs, pattern bindings),
  * its fully inferred type (local Hindley-Milner-style unification over ``sema.types``),
  * its ownership effect (does this use MOVE the value out of its binding?), and
  * its drop plan (which owned bindings are cleaned up at scope exit / early return, in LIFO order).

It composes the existing semantic pieces instead of re-inventing them: ``sema.symbols`` scopes, ``sema.types`` as the
type vocabulary, ``sema.ownership.COPY_TYPES`` for the copy rule, and ``sema.drop_scopes.DropScopePlanner`` for the
deterministic LIFO drop plans.

Honesty rules
  * Nothing is guessed: an unresolved name, a mismatched type, an uninferable literal (``null`` / ``[]`` with no context)
    or a use after move is a DIAGNOSTIC, never a silent default.
  * ``HirModule.ready_for_lowering`` is True only when there are no error diagnostics AND ``verify()`` finds no
    untyped node, unresolved symbol or inconsistent drop plan; ``require_ready()`` raises otherwise.
  * Moves are tracked per branch: a value moved in only some ``match`` arms is MAYBE-moved - using it afterwards is an
    error and its scope-exit drop is flagged ``conditional`` (the backend needs a drop flag).
Ownership model (matching WHISP-040): Int/Float/Bool/String/Unit and functions are Copy; List/Map/Struct/Enum/PyObject are
owned and are moved when bound (``let b = a``), returned, put in a list, or piped; operators and ``match`` subjects borrow.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Iterable, Optional, Sequence

from whisper_lang.frontend import ast_nodes as A
from whisper_lang.sema import types as T
from whisper_lang.sema.drop_scopes import DropScopePlanner
from whisper_lang.sema.ownership import COPY_TYPES
from whisper_lang.sema.symbols import DuplicateSymbolError, Scope, Symbol, SymbolError, SymbolKind


class HirError(ValueError):
    """The module is not ready for lowering (carries the problems)."""

    def __init__(self, message: str, problems: Sequence[str] = ()):
        super().__init__(message)
        self.problems = list(problems)


@dataclass(frozen=True)
class HirDiagnostic:
    code: str
    message: str
    span: Optional[A.Span] = None
    severity: str = "error"

    def __str__(self) -> str:
        where = f" at {self.span.label()}" if self.span is not None else ""
        return f"{self.severity} {self.code}{where}: {self.message}"


# ----------------------------------------------------------------------------------------------- types
@dataclass(frozen=True)
class TVar(T.Type):
    """An inference variable; must be resolved by the end of annotation."""
    id: int

    def __str__(self) -> str:
        return f"?{self.id}"


class _Error(T.Type):
    """Poison type: unifies with everything so one mistake does not cascade into dozens of diagnostics."""

    def __str__(self) -> str:
        return "<error>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Error)

    def __hash__(self) -> int:
        return 7


ERROR = _Error()
_PRIMS = {n.lower(): getattr(T, n.upper() if n != "PyObject" else "PYOBJECT") for n in ("Int", "Float", "Bool", "String", "Unit", "PyObject")}
_ARITH, _CMP_ORD, _CMP_EQ, _LOGIC = {"+", "-", "*", "/", "%"}, {"<", ">", "<=", ">="}, {"==", "!="}, {"and", "or", "&&", "||"}


def is_copy(t: T.Type) -> bool:
    if isinstance(t, (TVar, _Error, T.FunctionType)):
        return True
    if isinstance(t, T.PrimitiveType):
        return t.name.lower() in COPY_TYPES or t.name == "Unit"
    if isinstance(t, T.OptionType):
        return is_copy(t.inner)
    if isinstance(t, T.TupleType):
        return all(is_copy(e) for e in t.elements)
    return False


class _Subst:
    def __init__(self) -> None:
        self.map: dict[int, T.Type] = {}
        self._n = 0

    def fresh(self) -> TVar:
        self._n += 1
        return TVar(self._n)

    def find(self, t: T.Type) -> T.Type:
        while isinstance(t, TVar) and t.id in self.map:
            t = self.map[t.id]
        return t

    def occurs(self, v: TVar, t: T.Type) -> bool:
        t = self.find(t)
        if t == v:
            return True
        return any(self.occurs(v, c) for c in _children(t))

    def unify(self, a: T.Type, b: T.Type) -> bool:
        a, b = self.find(a), self.find(b)
        if a is b or a == b or isinstance(a, _Error) or isinstance(b, _Error):
            return True
        if isinstance(a, TVar) or isinstance(b, TVar):
            v, other = (a, b) if isinstance(a, TVar) else (b, a)
            if self.occurs(v, other):
                return False
            self.map[v.id] = other
            return True
        if type(a) is not type(b):
            return False
        if isinstance(a, T.ListType):
            return self.unify(a.element, b.element)
        if isinstance(a, T.OptionType):
            return self.unify(a.inner, b.inner)
        if isinstance(a, T.MapType):
            return self.unify(a.key, b.key) and self.unify(a.value, b.value)
        if isinstance(a, T.ResultType):
            return self.unify(a.ok, b.ok) and self.unify(a.error, b.error)
        if isinstance(a, T.TupleType):
            return len(a.elements) == len(b.elements) and all(self.unify(x, y) for x, y in zip(a.elements, b.elements))
        if isinstance(a, T.FunctionType):
            return (len(a.parameters) == len(b.parameters) and all(self.unify(x, y) for x, y in zip(a.parameters, b.parameters))
                    and self.unify(a.returns, b.returns))
        if isinstance(a, (T.StructType, T.EnumType)):
            return a.name == b.name
        return False

    def zonk(self, t: T.Type) -> T.Type:
        t = self.find(t)
        if isinstance(t, T.ListType):
            return T.ListType(self.zonk(t.element))
        if isinstance(t, T.OptionType):
            return T.OptionType(self.zonk(t.inner))
        if isinstance(t, T.MapType):
            return T.MapType(self.zonk(t.key), self.zonk(t.value))
        if isinstance(t, T.ResultType):
            return T.ResultType(self.zonk(t.ok), self.zonk(t.error))
        if isinstance(t, T.TupleType):
            return T.TupleType(tuple(self.zonk(e) for e in t.elements))
        if isinstance(t, T.FunctionType):
            return T.FunctionType(tuple(self.zonk(p) for p in t.parameters), self.zonk(t.returns))
        return t


def _children(t: T.Type) -> tuple:
    if isinstance(t, T.ListType):
        return (t.element,)
    if isinstance(t, T.OptionType):
        return (t.inner,)
    if isinstance(t, T.MapType):
        return (t.key, t.value)
    if isinstance(t, T.ResultType):
        return (t.ok, t.error)
    if isinstance(t, T.TupleType):
        return t.elements
    if isinstance(t, T.FunctionType):
        return (*t.parameters, t.returns)
    return ()


def _has_var(t: T.Type) -> bool:
    return isinstance(t, TVar) or any(_has_var(c) for c in _children(t))


def _has_error(t: T.Type) -> bool:
    return isinstance(t, _Error) or any(_has_error(c) for c in _children(t))


# ----------------------------------------------------------------------------------------------- HIR nodes
@dataclass
class HirNode:
    ast: Any
    type: T.Type
    span: A.Span


@dataclass
class HirLiteral(HirNode):
    value: object = None


@dataclass
class HirName(HirNode):
    symbol: Optional[Symbol] = None
    moves: bool = False            # this use moves the value out of its binding


@dataclass
class HirBinary(HirNode):
    op: str = ""
    left: Any = None
    right: Any = None


@dataclass
class HirPipe(HirNode):
    value: Any = None
    callee: Any = None


@dataclass
class HirList(HirNode):
    items: list = field(default_factory=list)


@dataclass(frozen=True)
class HirDrop:
    var_name: str
    symbol: Symbol
    reason: str                    # scope_exit | early_return
    conditional: bool = False      # only on some paths: the backend needs a drop flag


@dataclass
class HirLet(HirNode):
    symbol: Optional[Symbol] = None
    value: Any = None
    owned: bool = False


@dataclass
class HirReturn(HirNode):
    value: Any = None
    drops: list = field(default_factory=list)       # everything still owned in every enclosing scope, LIFO


@dataclass
class HirBlock(HirNode):
    body: list = field(default_factory=list)
    drops: list = field(default_factory=list)        # scope-exit drops, LIFO
    owned: list = field(default_factory=list)        # owned symbols declared directly in this block
    moved: list = field(default_factory=list)        # ... of which are definitely moved out before the end
    always_returns: bool = False


@dataclass
class HirPattern:
    ast: Any
    kind: str                                         # wildcard | bind | variant | literal
    type: T.Type
    span: A.Span
    symbol: Optional[Symbol] = None
    variant: Optional[str] = None
    subpatterns: list = field(default_factory=list)
    value: object = None


@dataclass
class HirArm:
    ast: Any
    pattern: HirPattern
    value: Any
    span: A.Span


@dataclass
class HirMatch(HirNode):
    subject: Any = None
    arms: list = field(default_factory=list)
    exhaustive: bool = False


@dataclass
class HirParam:
    ast: Any
    symbol: Symbol
    type: T.Type
    span: A.Span


@dataclass
class HirFn(HirNode):
    symbol: Optional[Symbol] = None
    params: list = field(default_factory=list)
    returns: T.Type = T.UNIT
    body: Optional[HirBlock] = None
    fn_type: Optional[T.FunctionType] = None
    is_public: bool = False
    param_drops: list = field(default_factory=list)  # owned parameters are dropped by the callee at normal exit


@dataclass
class HirStruct(HirNode):
    symbol: Optional[Symbol] = None
    is_public: bool = False


@dataclass
class HirModule:
    items: list
    diagnostics: list
    symbols: dict                                     # module-level name -> Symbol
    _types: dict = field(default_factory=dict, repr=False)

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.severity == "error"]

    def type_of(self, symbol: Symbol) -> T.Type:
        return self._types[id(symbol)]

    def walk(self) -> Iterable[Any]:
        for it in self.items:
            yield from _walk(it)

    def verify(self) -> list:
        """Structural problems that would break lowering (empty = fully typed, resolved and drop-consistent)."""
        problems: list[str] = []
        for n in self.walk():
            if isinstance(n, (HirNode, HirPattern, HirParam)):
                if isinstance(n.type, TVar) or _has_var(n.type):
                    problems.append(f"{type(n).__name__} at {n.span.label()} has an unresolved type {n.type}")
                if _has_error(n.type):
                    problems.append(f"{type(n).__name__} at {n.span.label()} has an error type")
            if isinstance(n, HirName) and n.symbol is None:
                problems.append(f"name at {n.span.label()} has no resolved symbol")
            if isinstance(n, HirBlock):
                owned_ids = {id(s) for s in n.owned}
                moved_ids = {id(s) for s in n.moved}
                dropped_ids = {id(d.symbol) for d in n.drops}
                if not moved_ids <= owned_ids or not dropped_ids <= owned_ids:
                    problems.append(f"block at {n.span.label()} drops or moves a binding it does not own")
                if not n.always_returns and (moved_ids | dropped_ids) != owned_ids:
                    problems.append(f"block at {n.span.label()} neither drops nor moves every owned binding")
                if moved_ids & dropped_ids and not any(d.conditional for d in n.drops if id(d.symbol) in moved_ids):
                    problems.append(f"block at {n.span.label()} drops a moved binding unconditionally")
        return problems

    @property
    def ready_for_lowering(self) -> bool:
        return not self.errors and not self.verify()

    def require_ready(self) -> "HirModule":
        if not self.ready_for_lowering:
            problems = [str(d) for d in self.errors] + self.verify()
            raise HirError(f"module is not ready for lowering ({len(problems)} problem(s)): {problems[0]}", problems)
        return self

    def dump(self) -> str:
        return "\n".join(_dump(it, 0, self) for it in self.items) + "\n"


def _walk(node: Any) -> Iterable[Any]:
    yield node
    if is_dataclass(node):
        for f in fields(node):
            if f.name in ("ast", "type", "span", "symbol", "_types"):
                continue
            v = getattr(node, f.name)
            if isinstance(v, (list, tuple)):
                for x in v:
                    if is_dataclass(x) and not isinstance(x, (HirDrop, Symbol)):
                        yield from _walk(x)
            elif is_dataclass(v) and not isinstance(v, (HirDrop, Symbol)):
                yield from _walk(v)


def _dump(node: Any, depth: int, mod: HirModule) -> str:
    pad = "  " * depth
    name = type(node).__name__
    ty = getattr(node, "type", None)
    extra = ""
    if isinstance(node, HirName):
        extra = f" {node.symbol.name if node.symbol else '?'}{' (moves)' if node.moves else ''}"
    elif isinstance(node, (HirLet,)):
        extra = f" {node.symbol.name}{' (owned)' if node.owned else ''}"
    elif isinstance(node, HirFn):
        extra = f" {node.symbol.name}"
    elif isinstance(node, HirBinary):
        extra = f" {node.op}"
    elif isinstance(node, HirLiteral):
        extra = f" {node.value!r}"
    elif isinstance(node, HirPattern):
        extra = f" {node.kind}{' ' + node.symbol.name if node.symbol else ''}{' ' + node.variant if node.variant else ''}"
    drops = getattr(node, "drops", None)
    if drops:
        extra += " drops=[" + ", ".join(f"{d.var_name}:{d.reason}{'?' if d.conditional else ''}" for d in drops) + "]"
    lines = [f"{pad}{name}{extra}" + (f" : {ty}" if ty is not None else "")]
    if is_dataclass(node):
        for f in fields(node):
            if f.name in ("ast", "type", "span", "symbol", "drops", "_types", "owned", "moved"):
                continue
            v = getattr(node, f.name)
            kids = v if isinstance(v, (list, tuple)) else [v]
            for k in kids:
                if is_dataclass(k) and not isinstance(k, (HirDrop, Symbol)):
                    lines.append(_dump(k, depth + 1, mod))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- annotator
class _Annotator:
    def __init__(self, enums: Sequence[T.EnumType]):
        self.s = _Subst()
        self.diags: list[HirDiagnostic] = []
        self.module_scope = Scope(name="module")
        self.types: dict[int, T.Type] = {}
        self.struct_types: dict[str, T.StructType] = {}
        self.enums: dict[str, T.EnumType] = {e.name: e for e in enums}
        self.scope = self.module_scope
        self.planner: Optional[DropScopePlanner] = None
        self.state: dict[str, str] = {}              # drop key -> live | moved | maybe
        self.keys: dict[int, str] = {}               # id(symbol) -> unique drop key
        self.scope_owned: list[list[Symbol]] = []    # owned symbols per active block scope
        self.ret_type: T.Type = T.UNIT
        self.deferred_ops: list[tuple] = []
        self._n = 0

    # -- helpers
    def err(self, code: str, message: str, span: Optional[A.Span], severity: str = "error") -> None:
        self.diags.append(HirDiagnostic(code, message, span, severity))

    def unify(self, a: T.Type, b: T.Type, span, what: str) -> bool:
        if self.s.unify(a, b):
            return True
        self.err("E_TYPE_MISMATCH", f"{what}: expected {self.s.zonk(b)}, found {self.s.zonk(a)}", span)
        return False

    def declare(self, name: str, kind: SymbolKind, node, ty: T.Type, mutable: bool = False, type_ref=None) -> Optional[Symbol]:
        try:
            sym = Symbol(name, kind, declaration=node, span=node.span, mutable=mutable, type_ref=type_ref)
            self.scope.declare(sym)
        except DuplicateSymbolError as exc:
            self.err("E_DUPLICATE_SYMBOL", str(exc), node.span)
            return None
        except SymbolError as exc:
            self.err("E_BAD_IDENTIFIER", str(exc), node.span)
            return None
        self.types[id(sym)] = ty
        self._n += 1
        self.keys[id(sym)] = f"{name}#{self._n}"
        return sym

    def resolve_type(self, ref, span) -> T.Type:
        if ref is None:
            return ERROR
        if isinstance(ref, A.OptionalType):
            return T.OptionType(self.resolve_type(ref.inner, span))
        if isinstance(ref, A.NamedType):
            return self._named(ref.name, ref.span)
        self.err("E_UNKNOWN_TYPE", f"unsupported type annotation {type(ref).__name__}", span)
        return ERROR

    def _named(self, name: str, span) -> T.Type:
        n = name.strip()
        if "<" in n and n.endswith(">"):
            head, inner = n.split("<", 1)
            args, depth, cur = [], 0, ""
            for ch in inner[:-1]:
                if ch == "<":
                    depth += 1
                elif ch == ">":
                    depth -= 1
                if ch == "," and depth == 0:
                    args.append(cur)
                    cur = ""
                else:
                    cur += ch
            args.append(cur)
            parts = [self._named(a, span) for a in args]
            h = head.strip().lower()
            if h == "list" and len(parts) == 1:
                return T.ListType(parts[0])
            if h == "option" and len(parts) == 1:
                return T.OptionType(parts[0])
            if h == "map" and len(parts) == 2:
                return T.MapType(parts[0], parts[1])
            if h == "result" and len(parts) == 2:
                return T.ResultType(parts[0], parts[1])
            self.err("E_UNKNOWN_TYPE", f"unknown generic type {head.strip()!r} with {len(parts)} argument(s)", span)
            return ERROR
        if n.lower() in _PRIMS:
            return _PRIMS[n.lower()]
        if n in self.struct_types:
            return self.struct_types[n]
        if n in self.enums:
            return self.enums[n]
        self.err("E_UNKNOWN_TYPE", f"unknown type {n!r} (structs must be declared before use)", span)
        return ERROR

    # -- module
    def run(self, items: Sequence[Any]) -> HirModule:
        hir_items: list[Any] = []
        decls: list[tuple[Any, Any]] = []
        for it in items:                                   # pass 1: hoist structs (in order) and function signatures
            if isinstance(it, A.StructDecl):
                fields_t = []
                for f in it.fields:
                    fields_t.append((f.name, self.resolve_type(f.type, f.span) if f.type is not None else ERROR))
                    if f.type is None:
                        self.err("E_MISSING_FIELD_TYPE", f"field {f.name!r} of {it.name!r} needs a type", f.span)
                try:
                    st = T.StructType(it.name, tuple(fields_t))
                except T.TypeError as exc:
                    self.err("E_BAD_STRUCT", str(exc), it.span)
                    st = T.StructType(it.name, ())
                self.struct_types[it.name] = st
                sym = self.declare(it.name, SymbolKind.STRUCT, it, st)
                hir_items.append(HirStruct(it, st, it.span, sym, it.is_public))
            elif isinstance(it, A.FnDecl):
                params_t = []
                for p in it.params:
                    if p.type is None:
                        self.err("E_MISSING_PARAM_TYPE", f"parameter {p.name!r} of {it.name!r} needs a type annotation", p.span)
                        params_t.append(ERROR)
                    else:
                        params_t.append(self.resolve_type(p.type, p.span))
                ret = self.resolve_type(it.return_type, it.span) if it.return_type is not None else T.UNIT
                ft = T.FunctionType(tuple(params_t), ret)
                sym = self.declare(it.name, SymbolKind.FUNCTION, it, ft)
                decls.append((it, (sym, ft, params_t, ret)))
                hir_items.append(None)
            else:
                self.err("E_UNSUPPORTED_ITEM", f"unsupported top-level item {type(it).__name__}", getattr(it, "span", None))
        out: list[Any] = []
        fn_iter = iter(decls)
        for h in hir_items:
            if h is None:
                it, info = next(fn_iter)
                out.append(self.annotate_fn(it, *info))
            else:
                out.append(h)
        return self.finalize(out)

    # -- functions & blocks
    def annotate_fn(self, node: A.FnDecl, sym, ft: T.FunctionType, params_t: list, ret: T.Type) -> HirFn:
        saved_scope, saved_planner, saved_ret = self.scope, self.planner, self.ret_type
        self.scope = self.module_scope.child(f"fn {node.name}")
        self.planner = DropScopePlanner()
        self.planner.enter_scope()
        self.scope_owned.append([])
        self.ret_type = ret
        params = []
        for p, pt in zip(node.params, params_t):
            ps = self.declare(p.name, SymbolKind.VARIABLE, p, pt)
            if ps is not None:
                params.append(HirParam(p, ps, pt, p.span))
                self._register(ps, pt)
        body = self.block(node.body, new_scope=True)
        if not isinstance(self.s.find(ret), T.PrimitiveType) or ret != T.UNIT:
            if not body.always_returns:
                self.err("E_MISSING_RETURN", f"function {node.name!r} declares return type {self.s.zonk(ret)} but not every path returns", node.span)
        self._sync_moves(self.planner)
        param_drops = [HirDrop(self._base(d.var_name), self._sym_for(d.var_name), "scope_exit", self.state.get(d.var_name) == "maybe")
                       for d in self.planner.exit_scope("scope_exit")]
        owned_params = self.scope_owned.pop()
        fn = HirFn(node, ft, node.span, sym, params, ret, body, ft, node.is_public, param_drops)
        self.scope, self.planner, self.ret_type = saved_scope, saved_planner, saved_ret
        return fn

    def _register(self, sym: Symbol, ty: T.Type) -> bool:
        owned = not is_copy(ty)
        key = self.keys[id(sym)]
        self.state[key] = "live"
        if owned:
            self.planner.register_owned(key)
            self.scope_owned[-1].append(sym)
        return owned

    def _base(self, key: str) -> str:
        return key.split("#")[0]

    def _sym_for(self, key: str) -> Symbol:
        for sid, k in self.keys.items():
            if k == key:
                return self._sym_by_id[sid]
        raise KeyError(key)

    @property
    def _sym_by_id(self) -> dict:
        if not hasattr(self, "_sym_cache") or len(self._sym_cache) != len(self.keys):
            self._sym_cache = {}
            for sc in self._all_scopes():
                for s in sc.symbols.values():
                    self._sym_cache[id(s)] = s
        return self._sym_cache

    def _all_scopes(self) -> list:
        seen, out, stack = set(), [], [self.scope]
        while stack:
            sc = stack.pop()
            if id(sc) in seen:
                continue
            seen.add(id(sc))
            out.append(sc)
            if sc.parent is not None:
                stack.append(sc.parent)
        for sid, s in getattr(self, "_declared", {}).items():
            pass
        return out

    def _sync_moves(self, planner: DropScopePlanner) -> None:
        for key, st in self.state.items():
            if st == "moved":
                planner.mark_moved(key)

    def block(self, node: A.Block, new_scope: bool = True) -> HirBlock:
        saved = self.scope
        if new_scope:
            self.scope = self.scope.child("block")
        self.planner.enter_scope()
        self.scope_owned.append([])
        body, always = [], False
        for st in node.body:
            if always:
                self.err("W_UNREACHABLE", "statement after a return is unreachable", getattr(st, "span", node.span), "warning")
            h = self.stmt(st)
            body.append(h)
            if isinstance(h, HirReturn) or (isinstance(h, HirBlock) and h.always_returns):
                always = True
        owned = self.scope_owned.pop()
        self._sync_moves(self.planner)
        raw = self.planner.exit_scope("scope_exit")
        drops = [] if always else [HirDrop(self._base(d.var_name), self._sym_by_key(owned, d.var_name), "scope_exit", self.state.get(d.var_name) == "maybe")
                                   for d in raw]
        moved = [s for s in owned if self.state.get(self.keys[id(s)]) == "moved"]
        # variables that are only MAYBE moved still appear in `drops` (conditional); definitely-moved ones appear in `moved`
        if not always:
            for s in owned:
                if self.state.get(self.keys[id(s)]) == "maybe" and all(id(d.symbol) != id(s) for d in drops):
                    drops.append(HirDrop(s.name, s, "scope_exit", True))
        blk = HirBlock(node, T.UNIT, node.span, body, drops, owned, moved if not always else list(owned), always)
        self.scope = saved
        return blk

    def _sym_by_key(self, owned: list, key: str) -> Symbol:
        for s in owned:
            if self.keys[id(s)] == key:
                return s
        return self._sym_for(key)

    def stmt(self, st: Any) -> Any:
        if isinstance(st, A.Let):
            return self.let(st)
        if isinstance(st, A.Return):
            return self.ret(st)
        if isinstance(st, A.Block):
            return self.block(st, new_scope=True)
        return self.expr(st, move=False)

    def let(self, node: A.Let) -> HirLet:
        value = self.expr(node.value, move=True)
        ty = value.type
        if node.type_annotation is not None:
            ann = self.resolve_type(node.type_annotation, node.span)
            self.unify(value.type, ann, node.span, f"let {node.name!r}")
            ty = ann
        sym = self.declare(node.name, SymbolKind.VARIABLE, node, ty, mutable=bool(node.mutable), type_ref=node.type_annotation)
        owned = False
        if sym is not None:
            owned = self._register(sym, ty)
        return HirLet(node, ty, node.span, sym, value, owned)

    def ret(self, node: A.Return) -> HirReturn:
        if node.value is None:
            value, vt = None, T.UNIT
        else:
            value = self.expr(node.value, move=True)
            vt = value.type
        self.unify(vt, self.ret_type, node.span, "return value")
        snap = copy.deepcopy(self.planner)
        self._sync_moves(snap)
        drops = []
        for d in snap.unwind_all("early_return"):
            drops.append(HirDrop(self._base(d.var_name), self._sym_for(d.var_name), "early_return", self.state.get(d.var_name) == "maybe"))
        return HirReturn(node, T.UNIT, node.span, value, drops)

    # -- expressions
    def expr(self, node: Any, move: bool = False) -> Any:
        if isinstance(node, A.Literal):
            return self.literal(node)
        if isinstance(node, A.Name):
            return self.name(node, move)
        if isinstance(node, A.Binary):
            return self.binary(node)
        if isinstance(node, A.Pipe):
            return self.pipe(node)
        if isinstance(node, A.ListLit):
            return self.list_lit(node)
        if isinstance(node, A.MatchExpr):
            return self.match(node, move)
        if isinstance(node, A.Block):
            return self.block(node, new_scope=True)
        self.err("E_UNSUPPORTED_EXPR", f"unsupported expression {type(node).__name__}", getattr(node, "span", None))
        return HirLiteral(node, ERROR, getattr(node, "span", A.Span(0, 0)), None)

    def literal(self, node: A.Literal) -> HirLiteral:
        kind = (node.kind or "").lower()
        ty: T.Type
        if kind == "int":
            ty = T.INT
        elif kind == "float":
            ty = T.FLOAT
        elif kind == "bool":
            ty = T.BOOL
        elif kind in ("string", "str"):
            ty = T.STRING
        elif kind in ("null", "none"):
            ty = T.OptionType(self.s.fresh())
        else:
            self.err("E_UNKNOWN_LITERAL", f"unknown literal kind {node.kind!r}", node.span)
            ty = ERROR
        expected = {"int": int, "float": (int, float), "bool": bool, "string": str, "str": str}.get(kind)
        if expected is not None and (not isinstance(node.value, expected) or (kind == "int" and isinstance(node.value, bool))):
            self.err("E_BAD_LITERAL", f"{kind} literal has value {node.value!r}", node.span)
        return HirLiteral(node, ty, node.span, node.value)

    def name(self, node: A.Name, move: bool) -> HirName:
        sym = self.scope.lookup(node.ident)
        if sym is None:
            self.err("E_UNDEFINED_NAME", f"undefined name {node.ident!r}", node.span)
            return HirName(node, ERROR, node.span, None, False)
        ty = self.types[id(sym)]
        if sym.kind in (SymbolKind.STRUCT, SymbolKind.ENUM):
            self.err("E_NOT_A_VALUE", f"{node.ident!r} is a type, not a value", node.span)
            return HirName(node, ERROR, node.span, sym, False)
        key = self.keys[id(sym)]
        st = self.state.get(key, "live")
        if st == "moved":
            self.err("E_USE_AFTER_MOVE", f"{node.ident!r} was moved and can no longer be used", node.span)
        elif st == "maybe":
            self.err("E_USE_AFTER_MAYBE_MOVE", f"{node.ident!r} may have been moved on some path and can no longer be used", node.span)
        moves = bool(move and not is_copy(self.s.find(ty)) and sym.kind is SymbolKind.VARIABLE)
        if moves and st == "live":
            self.state[key] = "moved"
        return HirName(node, ty, node.span, sym, moves)

    def binary(self, node: A.Binary) -> HirBinary:
        left, right = self.expr(node.left), self.expr(node.right)
        op = node.op
        if op in _ARITH:
            self.unify(right.type, left.type, node.span, f"operands of {op!r}")
            self.deferred_ops.append((node.span, op, left.type))
            ty = left.type
        elif op in _CMP_EQ or op in _CMP_ORD:
            self.unify(right.type, left.type, node.span, f"operands of {op!r}")
            if op in _CMP_ORD:
                self.deferred_ops.append((node.span, op, left.type))
            ty = T.BOOL
        elif op in _LOGIC:
            self.unify(left.type, T.BOOL, node.span, f"left operand of {op!r}")
            self.unify(right.type, T.BOOL, node.span, f"right operand of {op!r}")
            ty = T.BOOL
        else:
            self.err("E_UNKNOWN_OPERATOR", f"unknown operator {op!r}", node.span)
            ty = ERROR
        return HirBinary(node, ty, node.span, op, left, right)

    def pipe(self, node: A.Pipe) -> HirPipe:
        value = self.expr(node.left, move=True)
        callee = self.expr(node.right)
        ct = self.s.find(callee.type)
        if isinstance(ct, T.FunctionType) and len(ct.parameters) == 1:
            self.unify(value.type, ct.parameters[0], node.span, "piped value")
            ty = ct.returns
        else:
            if not isinstance(ct, _Error):
                self.err("E_BAD_PIPE_TARGET", f"right side of |> must be a one-argument function, found {self.s.zonk(ct)}", node.span)
            ty = ERROR
        return HirPipe(node, ty, node.span, value, callee)

    def list_lit(self, node: A.ListLit) -> HirList:
        el = self.s.fresh()
        items = []
        for it in node.items:
            h = self.expr(it, move=True)
            self.unify(h.type, el, getattr(it, "span", node.span), "list element")
            items.append(h)
        return HirList(node, T.ListType(el), node.span, items)

    # -- match
    def match(self, node: A.MatchExpr, move: bool) -> HirMatch:
        subject = self.expr(node.subject)
        result = self.s.fresh()
        before = dict(self.state)
        after_states, arms = [], []
        covered, has_catch_all, bool_seen = set(), False, set()
        for arm in node.cases:
            self.state = dict(before)
            saved = self.scope
            self.scope = self.scope.child("arm")
            pat = self.pattern(arm.pattern, subject.type)
            value = self.expr(arm.value, move=move)
            self.unify(value.type, result, arm.span, "match arm")
            self.scope = saved
            after_states.append(self.state)
            arms.append(HirArm(arm, pat, value, arm.span))
            if pat.kind in ("wildcard", "bind"):
                if has_catch_all:
                    self.err("W_UNREACHABLE_ARM", "arm is unreachable: an earlier arm already matches everything", arm.span, "warning")
                has_catch_all = True
            elif pat.kind == "variant":
                if pat.variant in covered and all(sp.kind in ("wildcard", "bind") for sp in pat.subpatterns):
                    self.err("W_UNREACHABLE_ARM", f"arm for {pat.variant!r} is unreachable: already covered", arm.span, "warning")
                if all(sp.kind in ("wildcard", "bind") for sp in pat.subpatterns):
                    covered.add(pat.variant)
            elif pat.kind == "literal" and isinstance(pat.value, bool):
                bool_seen.add(pat.value)
        merged = dict(before)
        if after_states:
            for key in before:
                vals = [st.get(key, before[key]) for st in after_states]
                if all(v == "moved" for v in vals):
                    merged[key] = "moved"
                elif any(v in ("moved", "maybe") for v in vals):
                    merged[key] = "maybe"
                else:
                    merged[key] = before[key]
        self.state = merged
        st = self.s.find(subject.type)
        exhaustive = has_catch_all
        if not exhaustive:
            if isinstance(st, T.EnumType):
                missing = [v for v, _ in st.variants if v not in covered]
                exhaustive = not missing
                if missing:
                    self.err("E_NON_EXHAUSTIVE", f"match on {st.name} misses variant(s): {', '.join(missing)}", node.span)
            elif isinstance(st, T.OptionType):
                missing = [v for v in ("Some", "None") if v not in covered]
                exhaustive = not missing
                if missing:
                    self.err("E_NON_EXHAUSTIVE", f"match on {self.s.zonk(st)} misses: {', '.join(missing)}", node.span)
            elif st == T.BOOL and bool_seen == {True, False}:
                exhaustive = True
            elif not isinstance(st, (_Error, TVar)):
                self.err("E_NON_EXHAUSTIVE", f"match on {self.s.zonk(st)} needs a wildcard or binding arm", node.span)
        if not node.cases:
            self.err("E_EMPTY_MATCH", "match has no arms", node.span)
        return HirMatch(node, result, node.span, subject, arms, exhaustive)

    def pattern(self, p: Any, subject_t: T.Type) -> HirPattern:
        span = getattr(p, "span", A.Span(0, 0))
        if isinstance(p, A.Wildcard):
            return HirPattern(p, "wildcard", subject_t, span)
        if isinstance(p, A.Bind):
            sym = self.declare(p.name, SymbolKind.VARIABLE, p, subject_t)
            if sym is not None:
                self._register_binding(sym, subject_t)
            return HirPattern(p, "bind", subject_t, span, sym)
        if isinstance(p, A.Literal):
            lit = self.literal(p)
            self.unify(lit.type, subject_t, span, "literal pattern")
            return HirPattern(p, "literal", lit.type, span, value=p.value)
        if isinstance(p, A.EnumPat):
            st = self.s.find(subject_t)
            payload: Optional[tuple] = None
            if isinstance(st, T.OptionType) and p.name in ("Some", "None"):
                payload = (st.inner,) if p.name == "Some" else ()
            elif isinstance(st, T.EnumType):
                payload = next((pl for v, pl in st.variants if v == p.name), None)
                if payload is None:
                    self.err("E_UNKNOWN_VARIANT", f"{st.name} has no variant {p.name!r}", span)
            elif isinstance(st, TVar):
                owner = next((e for e in self.enums.values() if any(v == p.name for v, _ in e.variants)), None)
                if owner is not None:
                    self.unify(owner, subject_t, span, "enum pattern")
                    payload = next(pl for v, pl in owner.variants if v == p.name)
                else:
                    self.err("E_UNKNOWN_VARIANT", f"no known enum has a variant {p.name!r}", span)
            elif not isinstance(st, _Error):
                self.err("E_PATTERN_TYPE", f"variant pattern {p.name!r} cannot match a value of type {self.s.zonk(st)}", span)
            subs = []
            if payload is not None and len(p.cases) != len(payload):
                self.err("E_PATTERN_ARITY", f"variant {p.name!r} carries {len(payload)} value(s) but the pattern has {len(p.cases)}", span)
            for i, sp in enumerate(p.cases):
                pt = payload[i] if payload is not None and i < len(payload) else ERROR
                subs.append(self.pattern(sp, pt))
            return HirPattern(p, "variant", subject_t, span, variant=p.name, subpatterns=subs)
        self.err("E_BAD_PATTERN", f"unsupported pattern {type(p).__name__}", span)
        return HirPattern(p, "wildcard", ERROR, span)

    def _register_binding(self, sym: Symbol, ty: T.Type) -> None:
        # Pattern bindings borrow from the (borrowed) subject: they are tracked for use/move but own nothing to drop.
        self.state[self.keys[id(sym)]] = "live"

    # -- end of module: resolve every type, then validate deferred operator constraints
    def finalize(self, items: list) -> HirModule:
        for n in (x for it in items for x in _walk(it)):
            if isinstance(n, (HirNode, HirPattern, HirParam)):
                z = self.s.zonk(n.type)
                if _has_var(z):
                    self.err("E_CANNOT_INFER", "cannot infer a type here; add a type annotation", n.span)
                    z = ERROR
                n.type = z
            if isinstance(n, HirFn):
                n.returns = self.s.zonk(n.returns)
        for sid in list(self.types):
            self.types[sid] = self.s.zonk(self.types[sid])
        for span, op, t in self.deferred_ops:
            z = self.s.zonk(t)
            if isinstance(z, _Error):
                continue
            ok = z in (T.INT, T.FLOAT) or (op == "+" and z == T.STRING) or (op in _CMP_ORD and z == T.STRING)
            if not ok:
                self.err("E_BAD_OPERAND", f"operator {op!r} is not defined for {z}", span)
        syms = {name: s for name, s in self.module_scope.symbols.items()}
        return HirModule(items, self.diags, syms, dict(self.types))


def build_hir(items: Sequence[Any], *, enums: Sequence[T.EnumType] = ()) -> HirModule:
    """Annotate a module (a sequence of ``FnDecl`` / ``StructDecl`` AST nodes) into HIR."""
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise HirError("items must be a sequence of AST declarations")
    return _Annotator(enums).run(list(items))


__all__ = ["HirError", "HirDiagnostic", "HirModule", "HirFn", "HirBlock", "HirLet", "HirReturn", "HirName", "HirLiteral", "HirBinary",
           "HirPipe", "HirList", "HirMatch", "HirArm", "HirPattern", "HirParam", "HirStruct", "HirDrop", "TVar", "ERROR", "is_copy", "build_hir"]
