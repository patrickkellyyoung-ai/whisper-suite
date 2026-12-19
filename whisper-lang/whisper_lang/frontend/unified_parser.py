"""WHISP-201: canonical unified parser for Whisper (.wh).

One recursive-descent + Pratt parser over the indent-aware lexer that
accepts BOTH block styles interchangeably and normalizes them into a
single AST:

* Python-indent blocks   ``fn add(a: int, b: int) -> int:\\n    return a + b``
* Optional brace blocks  ``fn add(a: int, b: int) -> int { return a + b }``

Every node carries an exact ``Span(line, col, start, end)`` taken from
the lexer tokens (1-based line/col, 0-based absolute offsets).  The
same construct parsed in either style yields an identical tree modulo
spans (see :func:`dump`); mixing styles in one file/module is legal -
each block independently picks indent or braces.

Grammar (excerpt)::

    module   := item*
    item     := pyimport | import | struct/type | schema | agent | enum | fn | shader | stmt
    block    := "{" stmt* "}" | ":" INDENT stmt* DEDENT
    fn       := ["pub"] ["async"] "fn" IDENT "(" params ")" ["->" type] block
    struct   := "struct" IDENT (":" INDENT field+ DEDENT | "{" field* "}")
    enum     := "enum" IDENT (":" INDENT variant+ DEDENT | "{" variant* "}")
    stmt     := let/var | return | if/elif/else | while | for | break
              | continue | assign | exprstmt | match-expr
    for      := "for" ["await"] IDENT "in" expr block
    match    := "match" expr (":" INDENT arm+ DEDENT | "{" arm* "}")
    arm      := pattern ["if" guard] "=>" expr
    expr     := Pratt over or/and/not, comparison, additive,
                multiplicative, unary, postfix(call/index/attr/?), atom
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

from whisper_lang.frontend.lexer import Span, Token, tokenize
from whisper_lang.v2_ai.agent_syntax import AgentSpec, AgentSyntaxError, parse_agent_tokens
from whisper_lang.v2_ai.prompt_literals import PromptLiteralError, PromptTemplate, parse_prompt_template
from whisper_lang.v2_ai.tensor_syntax import TensorSyntaxError, parse_tensor_tokens
from whisper_lang.v2_ai.wgsl_block_syntax import wgsl_body

__all__ = [
    "Span", "ParseError", "Module", "FnDecl", "Param", "StructDecl", "Field", "ShaderBlock", "SchemaDecl",
    "AgentDecl",
    "EnumDecl", "Variant", "Let", "Return", "If", "While", "For", "Break",
    "Continue", "Assign", "ExprStmt", "PyImport", "Import", "Block",
    "Literal", "PromptLiteral", "Name", "Binary", "Unary", "Call", "Index", "Attr", "ListLit",
    "MatchExpr", "MatchArm", "WildcardPat", "LiteralPat", "BindingPat",
    "VariantPat", "Try", "Await", "parse_module", "parse_module_recovering", "parse_source", "dump",
]


class ParseError(SyntaxError):
    def __init__(self, message: str, span: Optional[Span] = None):
        loc = f" (line {span.line}, col {span.col})" if span else ""
        super().__init__(f"{message}{loc}")
        self.span = span


# --------------------------------------------------------------------------
# AST nodes (all carry an exact lexer Span)
# --------------------------------------------------------------------------
@dataclass
class Node:
    span: Span


@dataclass
class Module(Node):
    items: list = field(default_factory=list)


@dataclass
class ShaderBlock(Node):
    code: str


@dataclass
class AgentDecl(Node):
    spec: AgentSpec


@dataclass
class Block(Node):
    body: list = field(default_factory=list)
    style: str = "indent"          # "indent" | "brace"


@dataclass
class Param(Node):
    name: str = ""
    type: Optional[str] = None


@dataclass
class Field(Node):
    name: str = ""
    type: Optional[str] = None


@dataclass
class Variant(Node):
    name: str = ""
    args: list = field(default_factory=list)   # type strings


@dataclass
class FnDecl(Node):
    name: str = ""
    params: list = field(default_factory=list)
    return_type: Optional[str] = None
    body: Optional[Block] = None
    is_async: bool = False
    is_pub: bool = False


@dataclass
class StructDecl(Node):
    name: str = ""
    fields: list = field(default_factory=list)


@dataclass
class SchemaDecl(Node):
    name: str
    fields: list[Field]


@dataclass
class EnumDecl(Node):
    name: str = ""
    variants: list = field(default_factory=list)


@dataclass
class PyImport(Node):
    module: str = ""
    alias: Optional[str] = None


@dataclass
class Import(Node):
    module: str = ""
    names: tuple = ()
    alias: Optional[str] = None


@dataclass
class Let(Node):
    name: str = ""
    value: object = None
    mutable: bool = False
    type: Optional[str] = None


@dataclass
class Return(Node):
    value: object = None


@dataclass
class If(Node):
    cond: object = None
    then: Optional[Block] = None
    elifs: list = field(default_factory=list)    # [(cond, Block)]
    otherwise: Optional[Block] = None


@dataclass
class While(Node):
    cond: object = None
    body: Optional[Block] = None


@dataclass
class For(Node):
    var: str = ""
    iterable: object = None
    body: Optional[Block] = None
    is_async: bool = False


@dataclass
class Break(Node):
    pass


@dataclass
class Continue(Node):
    pass


@dataclass
class Assign(Node):
    target: object = None
    op: str = "="
    value: object = None


@dataclass
class ExprStmt(Node):
    expr: object = None


# expressions
@dataclass
class Literal(Node):
    value: object = None
    kind: str = "int"

    def __post_init__(self):
        if isinstance(self.value, str) and self.kind == "string":
            if len(self.value) >= 2 and self.value[0] in "\"'" and self.value[-1] == self.value[0]:
                self.value = self.value[1:-1]


@dataclass
class PromptLiteral(Node):
    template: PromptTemplate


@dataclass
class Name(Node):
    ident: str = ""


@dataclass
class Binary(Node):
    op: str = ""
    left: object = None
    right: object = None


@dataclass
class Unary(Node):
    op: str = ""
    operand: object = None


@dataclass
class Call(Node):
    func: object = None
    args: list = field(default_factory=list)


@dataclass
class Index(Node):
    base: object = None
    index: object = None


@dataclass
class Attr(Node):
    base: object = None
    name: str = ""


@dataclass
class ListLit(Node):
    items: list = field(default_factory=list)


@dataclass
class Try(Node):
    operand: object = None


@dataclass
class Await(Node):
    operand: object = None


# patterns
@dataclass
class WildcardPat(Node):
    pass


@dataclass
class LiteralPat(Node):
    value: object = None


@dataclass
class BindingPat(Node):
    name: str = ""


@dataclass
class VariantPat(Node):
    name: str = ""
    args: list = field(default_factory=list)


@dataclass
class MatchArm(Node):
    pattern: object = None
    guard: object = None
    body: object = None


@dataclass
class MatchExpr(Node):
    subject: object = None
    arms: list = field(default_factory=list)


def _span(first: Span, last: Span) -> Span:
    return Span(first.line, first.col, first.start, last.end)


def dump(node) -> str:
    """Canonical span-free rendering: same program, either block style,
    dumps identically. Used by tests to prove style equivalence."""
    if node is None:
        return "None"
    if isinstance(node, Module):
        return "Module(" + " ".join(dump(i) for i in node.items) + ")"
    if isinstance(node, AgentDecl):
        return f"Agent({node.spec!r})"
    if isinstance(node, Block):
        return "Block[" + " ".join(dump(s) for s in node.body) + "]"
    if isinstance(node, FnDecl):
        params = ",".join(dump(p) for p in node.params)
        return (f"Fn({'async ' if node.is_async else ''}{node.name}({params})"
                f"->{node.return_type or ''} {dump(node.body)})")
    if isinstance(node, Param):
        return f"{node.name}:{node.type or ''}"
    if isinstance(node, StructDecl):
        return f"Struct({node.name} " + " ".join(dump(f) for f in node.fields) + ")"
    if isinstance(node, Field):
        return f"{node.name}:{node.type or ''}"
    if isinstance(node, EnumDecl):
        return f"Enum({node.name} " + " ".join(dump(v) for v in node.variants) + ")"
    if isinstance(node, Variant):
        return node.name + ("(" + ",".join(node.args) + ")" if node.args else "")
    if isinstance(node, PyImport):
        return f"PyImport({node.module} as {node.alias})"
    if isinstance(node, Import):
        return f"Import({node.module} {node.names} as {node.alias})"
    if isinstance(node, Let):
        return f"{'var' if node.mutable else 'let'} {node.name}:{node.type or ''}={dump(node.value)}"
    if isinstance(node, Return):
        return f"Return({dump(node.value)})"
    if isinstance(node, If):
        out = f"If({dump(node.cond)} {dump(node.then)}"
        for c, b in node.elifs:
            out += f" Elif({dump(c)} {dump(b)})"
        if node.otherwise is not None:
            out += f" Else({dump(node.otherwise)})"
        return out + ")"
    if isinstance(node, While):
        return f"While({dump(node.cond)} {dump(node.body)})"
    if isinstance(node, For):
        kind = "ForAwait" if node.is_async else "For"
        return f"{kind}({node.var} in {dump(node.iterable)} {dump(node.body)})"
    if isinstance(node, Break):
        return "Break"
    if isinstance(node, Continue):
        return "Continue"
    if isinstance(node, Assign):
        return f"Assign({node.op} {dump(node.target)} {dump(node.value)})"
    if isinstance(node, ExprStmt):
        return f"Expr({dump(node.expr)})"
    if isinstance(node, Literal):
        return repr(node.value)
    if isinstance(node, PromptLiteral):
        return f"Prompt{node.template.parts!r}"
    if isinstance(node, Name):
        return node.ident
    if isinstance(node, Binary):
        return f"({dump(node.left)} {node.op} {dump(node.right)})"
    if isinstance(node, Unary):
        return f"({node.op}{dump(node.operand)})"
    if isinstance(node, Call):
        return f"{dump(node.func)}(" + ",".join(dump(a) for a in node.args) + ")"
    if isinstance(node, Index):
        return f"{dump(node.base)}[{dump(node.index)}]"
    if isinstance(node, Attr):
        return f"{dump(node.base)}.{node.name}"
    if isinstance(node, ListLit):
        return "[" + ",".join(dump(i) for i in node.items) + "]"
    if isinstance(node, Try):
        return f"{dump(node.operand)}?"
    if isinstance(node, Await):
        return f"await {dump(node.operand)}"
    if isinstance(node, WildcardPat):
        return "_"
    if isinstance(node, LiteralPat):
        return repr(node.value)
    if isinstance(node, BindingPat):
        return node.name
    if isinstance(node, VariantPat):
        return node.name + "(" + ",".join(dump(a) for a in node.args) + ")"
    if isinstance(node, MatchArm):
        g = f" if {dump(node.guard)}" if node.guard is not None else ""
        return f"{dump(node.pattern)}{g} => {dump(node.body)}"
    if isinstance(node, MatchExpr):
        return "Match(" + dump(node.subject) + " " + " | ".join(dump(a) for a in node.arms) + ")"
    return repr(node)


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------
_BIN_PREC = {
    "or": 1, "and": 2,
    "==": 3, "!=": 3, "<": 3, ">": 3, "<=": 3, ">=": 3,
    "+": 4, "-": 4,
    "*": 5, "/": 5, "%": 5, "@": 5,
    "**": 6,
}
_ASSIGN_OPS = {"=", "+=", "-=", "*=", "/="}


class _Parser:
    def __init__(self, tokens: List[Token]):
        self.toks = tokens
        self.i = 0
        self.in_async_function = False

    # -- token helpers --
    def peek(self, ahead: int = 0) -> Token:
        j = min(self.i + ahead, len(self.toks) - 1)
        return self.toks[j]

    def next(self) -> Token:
        tok = self.toks[self.i]
        if self.i < len(self.toks) - 1:
            self.i += 1
        return tok

    def at(self, lexeme: str) -> bool:
        return self.peek().lexeme == lexeme

    def at_kind(self, kind: str) -> bool:
        return self.peek().kind == kind

    def expect(self, lexeme: str) -> Token:
        if not self.at(lexeme):
            t = self.peek()
            raise ParseError(f"expected {lexeme!r}, found {t.lexeme!r}", t.span)
        return self.next()

    def skip_newlines(self) -> None:
        while self.at_kind("NEWLINE"):
            self.next()

    def _end_of_stmt(self) -> Token:
        """Consume trailing NEWLINE (indent style) or ';' if present."""
        last = self.peek()
        if self.at_kind("NEWLINE"):
            return self.next()
        if self.at(";"):
            return self.next()
        return last

    # -- module --
    def parse_module(self, diagnostics: list[ParseError] | None = None) -> Module:
        start = self.peek().span
        items = []
        self.skip_newlines()
        while not self.at_kind("EOF"):
            if diagnostics is not None and self.at_kind("WGSL_ERROR"):
                tok = self.next()
                diagnostics.append(ParseError(tok.lexeme, tok.span))
            elif diagnostics is not None and self.at("agent") and self.peek(1).kind == "IDENT":
                index = self.i
                try:
                    items.append(self.parse_item())
                except ParseError as exc:
                    diagnostics.append(exc)
                    self.i = index
                    self.skip_invalid_agent()
            else:
                items.append(self.parse_item())
            self.skip_newlines()
        return Module(_span(start, self.toks[-1].span), items)

    def skip_invalid_agent(self) -> None:
        self.next()  # agent
        self.next()  # name
        if self.at("{"):
            opening, closing = "{", "}"
        elif self.at(":"):
            self.next()
            self.skip_newlines()
            if not self.at_kind("INDENT"):
                return
            opening, closing = "INDENT", "DEDENT"
        else:
            while not self.at_kind("NEWLINE") and not self.at_kind("EOF"):
                self.next()
            return
        self.next()
        depth = 1
        while depth and not self.at_kind("EOF"):
            kind = self.next().kind
            depth += int(kind == opening) - int(kind == closing)

    def parse_item(self):
        self.skip_newlines()
        tok = self.peek()
        if tok.kind == "WGSL_BLOCK":
            self.next()
            return ShaderBlock(tok.span, wgsl_body(tok.lexeme))
        word = tok.lexeme
        if word == "agent" and self.peek(1).kind == "IDENT":
            try:
                spec, self.i = parse_agent_tokens(self.toks, self.i)
            except AgentSyntaxError as exc:
                raise ParseError(str(exc), exc.span) from exc
            return AgentDecl(_span(tok.span, self.toks[self.i - 1].span), spec)
        if word == "pyimport":
            return self.parse_pyimport()
        if word in ("import", "from"):
            return self.parse_import()
        is_pub = False
        if word == "pub":
            self.next()
            is_pub = True
            word = self.peek().lexeme
        if word == "async" or word == "fn":
            return self.parse_fn(is_pub)
        if word in ("struct", "type") or (word == "schema" and self.peek(1).kind == "IDENT"):
            return self.parse_struct()
        if word == "enum":
            return self.parse_enum()
        return self.parse_stmt()

    def parse_pyimport(self) -> PyImport:
        first = self.next()  # pyimport
        mod_tok = self.next()
        if mod_tok.kind == "STRING":
            module = mod_tok.lexeme[1:-1]
        elif mod_tok.kind == "IDENT":
            parts = [mod_tok.lexeme]
            while self.at("."):
                self.next()
                parts.append(self.next().lexeme)
            module = ".".join(parts)
        else:
            raise ParseError("pyimport expects a module name or string", mod_tok.span)
        alias = None
        last = mod_tok
        if self.at("as"):
            self.next()
            at = self.next()
            alias = at.lexeme[1:-1] if at.kind == "STRING" else at.lexeme
            last = at
        end = self._end_of_stmt()
        return PyImport(_span(first.span, (end or last).span), module, alias)

    def parse_import(self) -> Import:
        first = self.next()
        names: tuple = ()
        alias = None
        module = ""
        if first.lexeme == "from":
            module = self.next().lexeme
            self.expect("import")
            ns = []
            while True:
                ns.append(self.next().lexeme)
                if self.at(","):
                    self.next()
                    continue
                break
            names = tuple(ns)
            last = self.toks[self.i - 1]
        else:
            module = self.next().lexeme
            last = self.toks[self.i - 1]
            if self.at("as"):
                self.next()
                alias = self.next().lexeme
                last = self.toks[self.i - 1]
        end = self._end_of_stmt()
        return Import(_span(first.span, (end or last).span), module, names, alias)

    # -- declarations --
    def parse_type(self) -> str:
        tok = self.peek()
        if tok.kind not in ("IDENT", "KEYWORD"):
            raise ParseError("expected type name", tok.span)
        self.next()
        ty = tok.lexeme
        if ty == "tensor" and self.at("<"):
            try:
                tensor, self.i = parse_tensor_tokens(self.toks, self.i)
            except TensorSyntaxError as exc:
                raise ParseError(str(exc), exc.span) from exc
            ty = str(tensor)
        elif ty == "stream" and self.at("<"):
            self.next()
            inner = self.parse_type()
            self.expect(">")
            ty = f"stream<{inner}>"
        elif self.at("["):
            self.next()
            inner = self.parse_type()
            end = self.expect("]")
            ty = f"{ty}[{inner}]"
            _ = end
        if self.at("?"):
            self.next()
            ty += "?"
        return ty

    def parse_fn(self, is_pub: bool = False) -> FnDecl:
        first = self.peek()
        is_async = False
        if self.at("async"):
            self.next()
            is_async = True
        self.expect("fn")
        name_tok = self.next()
        if name_tok.kind not in ("IDENT", "KEYWORD"):
            raise ParseError("expected function name", name_tok.span)
        self.expect("(")
        params: List[Param] = []
        self.skip_newlines()
        if not self.at(")"):
            while True:
                self.skip_newlines()
                pstart = self.peek()
                pname = self.next().lexeme
                ptype = None
                pend = pstart
                if self.at(":"):
                    self.next()
                    ptype = self.parse_type()
                    pend = self.toks[self.i - 1]
                params.append(Param(_span(pstart.span, pend.span), pname, ptype))
                self.skip_newlines()
                if self.at(","):
                    self.next()
                    continue
                break
        self.expect(")")
        ret = None
        if self.at("->"):
            self.next()
            ret = self.parse_type()
        enclosing_async = self.in_async_function
        self.in_async_function = is_async
        try:
            body = self.parse_block()
        finally:
            self.in_async_function = enclosing_async
        return FnDecl(_span(first.span, body.span), name_tok.lexeme, params, ret,
                      body, is_async, is_pub)

    def parse_block(self) -> Block:
        """Accept either ``{ stmts }`` or ``: INDENT stmts DEDENT`` (the
        colon is optional before a brace block)."""
        if self.at("{"):
            open_tok = self.next()
            body = []
            self.skip_newlines()
            while not self.at("}"):
                if self.at_kind("EOF"):
                    raise ParseError("unterminated brace block", open_tok.span)
                body.append(self.parse_stmt())
                self.skip_newlines()
            close = self.expect("}")
            return Block(_span(open_tok.span, close.span), body, "brace")
        if self.at(":"):
            colon = self.next()
            self.skip_newlines()
            if not self.at_kind("INDENT"):
                raise ParseError("expected indented block after ':'", self.peek().span)
            indent_tok = self.next()
            body = []
            self.skip_newlines()
            while not self.at_kind("DEDENT") and not self.at_kind("EOF"):
                body.append(self.parse_stmt())
                self.skip_newlines()
            if not self.at_kind("DEDENT"):
                raise ParseError("unterminated indented block", indent_tok.span)
            ded = self.next()
            return Block(_span(colon.span, ded.span), body, "indent")
        t = self.peek()
        raise ParseError("expected ':' block or '{' block", t.span)

    def parse_struct(self) -> StructDecl | SchemaDecl:
        first = self.next()  # struct | type | schema
        kind = "schema" if first.lexeme == "schema" else "struct"
        name_tok = self.next()
        fields: List[Field] = []
        if self.at("{"):
            self.next()
            self.skip_newlines()
            while not self.at("}"):
                if self.at_kind("EOF"):
                    raise ParseError(f"unterminated {kind} block", first.span)
                fstart = self.peek()
                if fstart.kind not in ("IDENT", "KEYWORD"):
                    raise ParseError(f"expected {kind} field name", fstart.span)
                fname = self.next().lexeme
                ftype = None
                fend = fstart
                if self.at(":"):
                    self.next()
                    ftype = self.parse_type()
                    fend = self.toks[self.i - 1]
                fields.append(Field(_span(fstart.span, fend.span), fname, ftype))
                if self.at(",") or self.at(";"):
                    self.next()
                self.skip_newlines()
            end = self.expect("}")
        elif self.at(":"):
            self.next()
            self.skip_newlines()
            if not self.at_kind("INDENT"):
                raise ParseError(f"expected indented {kind} fields", self.peek().span)
            self.next()
            self.skip_newlines()
            while not self.at_kind("DEDENT") and not self.at_kind("EOF"):
                fstart = self.peek()
                if kind == "schema" and fstart.kind not in ("IDENT", "KEYWORD"):
                    raise ParseError("expected schema field name", fstart.span)
                fname = self.next().lexeme
                ftype = None
                fend = fstart
                if self.at(":"):
                    self.next()
                    ftype = self.parse_type()
                    fend = self.toks[self.i - 1]
                fields.append(Field(_span(fstart.span, fend.span), fname, ftype))
                self._end_of_stmt()
                self.skip_newlines()
            if not self.at_kind("DEDENT"):
                raise ParseError(f"unterminated {kind} block", first.span)
            end = self.next()
        else:
            raise ParseError(f"expected '{{' or ':' after {kind} name", self.peek().span)
        if kind == "schema":
            return SchemaDecl(_span(first.span, end.span), name_tok.lexeme, fields)
        return StructDecl(_span(first.span, end.span), name_tok.lexeme, fields)

    def parse_enum(self) -> EnumDecl:
        first = self.expect("enum")
        name_tok = self.next()
        variants: List[Variant] = []

        def one_variant() -> Variant:
            vstart = self.peek()
            if vstart.kind not in ("IDENT", "KEYWORD"):
                raise ParseError("expected enum variant name", vstart.span)
            vname = self.next().lexeme
            args: list = []
            vend = self.toks[self.i - 1]
            if self.at("("):
                self.next()
                while not self.at(")"):
                    args.append(self.parse_type())
                    if self.at(","):
                        self.next()
                        continue
                    break
                vend = self.expect(")")
            return Variant(_span(vstart.span, vend.span), vname, args)

        if self.at("{"):
            self.next()
            self.skip_newlines()
            while not self.at("}"):
                if self.at_kind("EOF"):
                    raise ParseError("unterminated enum block", first.span)
                variants.append(one_variant())
                if self.at(","):
                    self.next()
                self.skip_newlines()
            end = self.expect("}")
        elif self.at(":"):
            self.next()
            self.skip_newlines()
            if not self.at_kind("INDENT"):
                raise ParseError("expected indented enum variants", self.peek().span)
            self.next()
            self.skip_newlines()
            while not self.at_kind("DEDENT") and not self.at_kind("EOF"):
                variants.append(one_variant())
                self._end_of_stmt()
                self.skip_newlines()
            if not self.at_kind("DEDENT"):
                raise ParseError("unterminated enum block", first.span)
            end = self.next()
        else:
            raise ParseError("expected '{' or ':' after enum name", self.peek().span)
        return EnumDecl(_span(first.span, end.span), name_tok.lexeme, variants)

    # -- statements --
    def parse_stmt(self):
        tok = self.peek()
        word = tok.lexeme
        if word in ("let", "var"):
            return self.parse_let()
        if word == "return":
            first = self.next()
            if self.at_kind("NEWLINE") or self.at("}") or self.at_kind("EOF") or self.at(";"):
                end = self._end_of_stmt()
                return Return(_span(first.span, (end or first).span), None)
            val = self.parse_expr()
            end = self._end_of_stmt()
            return Return(_span(first.span, (end or val).span if hasattr(end, "span") else val.span), val)
        if word == "if":
            return self.parse_if()
        if word == "while":
            first = self.next()
            cond = self.parse_expr()
            body = self.parse_block()
            return While(_span(first.span, body.span), cond, body)
        if word == "for":
            first = self.next()
            is_async = self.at("await") and self.peek(1).lexeme != "in"
            if is_async:
                marker = self.next()
                if not self.in_async_function:
                    raise ParseError("for await requires an async function", marker.span)
                if not self.at_kind("IDENT"):
                    raise ParseError("expected a binding name after for await", self.peek().span)
            var = self.next().lexeme
            self.expect("in")
            it = self.parse_expr()
            body = self.parse_block()
            return For(_span(first.span, body.span), var, it, body, is_async)
        if word == "break":
            first = self.next()
            end = self._end_of_stmt()
            return Break(_span(first.span, (end or first).span))
        if word == "continue":
            first = self.next()
            end = self._end_of_stmt()
            return Continue(_span(first.span, (end or first).span))
        if word in ("struct", "type"):
            return self.parse_struct()
        if word == "enum":
            return self.parse_enum()
        if word in ("async", "fn"):
            return self.parse_fn()
        if word == "pyimport":
            return self.parse_pyimport()
        if word in ("import", "from"):
            return self.parse_import()

        # expression / assignment statement
        expr = self.parse_expr()
        if self.peek().lexeme in _ASSIGN_OPS:
            op = self.next().lexeme
            val = self.parse_expr()
            end = self._end_of_stmt()
            return Assign(_span(expr.span, (end or val).span
                                if hasattr(end, "span") else val.span), expr, op, val)
        end = self._end_of_stmt()
        span = _span(expr.span, end.span) if hasattr(end, "span") else expr.span
        return ExprStmt(span, expr)

    def parse_let(self) -> Let:
        first = self.next()
        mutable = first.lexeme == "var"
        name_tok = self.next()
        ty = None
        if self.at(":"):
            self.next()
            ty = self.parse_type()
        value = None
        if self.at("="):
            self.next()
            value = self.parse_expr()
        end = self._end_of_stmt()
        last_span = end.span if hasattr(end, "span") else (
            value.span if value is not None else name_tok.span)
        return Let(_span(first.span, last_span), name_tok.lexeme, value, mutable, ty)

    def parse_if(self) -> If:
        first = self.expect("if")
        cond = self.parse_expr()
        then = self.parse_block()
        elifs = []
        otherwise = None
        end_span = then.span
        while True:
            save = self.i
            self.skip_newlines()
            if self.at("elif"):
                # in brace style elif may follow '}' directly; newline peek
                # already consumed - fine for both styles.
                self.next()
                c = self.parse_expr()
                b = self.parse_block()
                elifs.append((c, b))
                end_span = b.span
                continue
            if self.at("else"):
                self.next()
                otherwise = self.parse_block()
                end_span = otherwise.span
            else:
                self.i = save
            break
        return If(_span(first.span, end_span), cond, then, elifs, otherwise)

    # -- match / patterns --
    def parse_pattern(self):
        tok = self.peek()
        if tok.lexeme == "_":
            self.next()
            return WildcardPat(tok.span)
        if tok.lexeme == "-" and self.peek(1).kind == "NUMBER":
            minus = self.next()
            num = self.next()
            return LiteralPat(_span(minus.span, num.span), -float(num.lexeme)
                              if "." in num.lexeme else -int(num.lexeme))
        if tok.kind == "NUMBER":
            self.next()
            val = float(tok.lexeme) if "." in tok.lexeme else int(tok.lexeme)
            return LiteralPat(tok.span, val)
        if tok.kind == "STRING":
            self.next()
            return LiteralPat(tok.span, tok.lexeme[1:-1])
        if tok.lexeme in ("true", "false"):
            self.next()
            return LiteralPat(tok.span, tok.lexeme == "true")
        if tok.lexeme == "none":
            self.next()
            return LiteralPat(tok.span, None)
        name_tok = self.next()
        if self.at("("):
            self.next()
            args = []
            if not self.at(")"):
                while True:
                    args.append(self.parse_pattern())
                    if self.at(","):
                        self.next()
                        continue
                    break
            close = self.expect(")")
            return VariantPat(_span(name_tok.span, close.span), name_tok.lexeme, args)
        if name_tok.lexeme and name_tok.lexeme[0].isupper():
            return VariantPat(name_tok.span, name_tok.lexeme, [])
        return BindingPat(name_tok.span, name_tok.lexeme)

    def parse_match(self) -> MatchExpr:
        first = self.expect("match")
        subject = self.parse_expr()
        arms: List[MatchArm] = []

        def one_arm() -> MatchArm:
            pat = self.parse_pattern()
            guard = None
            if self.at("if"):
                self.next()
                guard = self.parse_expr()
            self.expect("=>")
            body = self.parse_expr()
            return MatchArm(_span(pat.span, body.span), pat, guard, body)

        if self.at("{"):
            self.next()
            self.skip_newlines()
            while not self.at("}"):
                if self.at_kind("EOF"):
                    raise ParseError("unterminated match block", first.span)
                arms.append(one_arm())
                if self.at(","):
                    self.next()
                self.skip_newlines()
            end = self.expect("}")
        elif self.at(":"):
            self.next()
            self.skip_newlines()
            if not self.at_kind("INDENT"):
                raise ParseError("expected indented match arms", self.peek().span)
            self.next()
            self.skip_newlines()
            while not self.at_kind("DEDENT") and not self.at_kind("EOF"):
                arms.append(one_arm())
                self._end_of_stmt()
                self.skip_newlines()
            if not self.at_kind("DEDENT"):
                raise ParseError("unterminated match block", first.span)
            end = self.next()
        else:
            raise ParseError("expected '{' or ':' after match subject", self.peek().span)
        return MatchExpr(_span(first.span, end.span), subject, arms)

    # -- expressions (Pratt) --
    def parse_expr(self, min_prec: int = 0):
        tok = self.peek()
        if tok.lexeme == "await":
            self.next()
            operand = self.parse_expr(7)
            left = Await(_span(tok.span, operand.span), operand)
        elif tok.lexeme == "not":
            self.next()
            operand = self.parse_expr(7)
            left = Unary(_span(tok.span, operand.span), "not", operand)
        elif tok.lexeme == "&":
            self.next()
            op = "&mut" if self.at("mut") else "&"
            if op == "&mut":
                self.next()
            operand = self.parse_expr(7)
            left = Unary(_span(tok.span, operand.span), op, operand)
        elif tok.lexeme in ("-", "+", "*"):
            self.next()
            operand = self.parse_expr(7)
            left = Unary(_span(tok.span, operand.span), tok.lexeme, operand)
        elif tok.lexeme == "match":
            left = self.parse_match()
        else:
            left = self.parse_postfix(self.parse_atom())
        while True:
            nxt = self.peek()
            if nxt.lexeme == "NEWLINE" or nxt.kind in ("EOF", "DEDENT", "INDENT"):
                break
            prec = _BIN_PREC.get(nxt.lexeme)
            if prec is None or prec < min_prec:
                break
            self.next()
            right = self.parse_expr(prec + 1)
            left = Binary(_span(left.span, right.span), nxt.lexeme, left, right)
        return left

    def parse_postfix(self, expr):
        while True:
            tok = self.peek()
            if tok.lexeme == "(":
                self.next()
                args = []
                self.skip_newlines()
                if not self.at(")"):
                    while True:
                        args.append(self.parse_expr())
                        self.skip_newlines()
                        if self.at(","):
                            self.next()
                            continue
                        break
                close = self.expect(")")
                expr = Call(_span(expr.span, close.span), expr, args)
                continue
            if tok.lexeme == "[":
                self.next()
                idx = self.parse_expr()
                close = self.expect("]")
                expr = Index(_span(expr.span, close.span), expr, idx)
                continue
            if tok.lexeme == ".":
                self.next()
                name_tok = self.next()
                expr = Attr(_span(expr.span, name_tok.span), expr, name_tok.lexeme)
                continue
            if tok.lexeme == "?":
                self.next()
                expr = Try(_span(expr.span, tok.span), expr)
                continue
            break
        return expr

    def parse_atom(self):
        tok = self.next()
        if tok.lexeme == "prompt" and self.at_kind("STRING"):
            quoted = self.next()
            try:
                template = parse_prompt_template(quoted.lexeme)
            except PromptLiteralError as exc:
                raise ParseError(str(exc), quoted.span) from exc
            node = PromptLiteral(_span(tok.span, quoted.span), template)
        elif tok.kind == "NUMBER":
            val = float(tok.lexeme) if "." in tok.lexeme else int(tok.lexeme.replace("_", ""))
            node = Literal(tok.span, val, "float" if isinstance(val, float) else "int")
        elif tok.kind == "STRING":
            node = Literal(tok.span, tok.lexeme, "string")
        elif tok.lexeme in ("true", "false"):
            node = Literal(tok.span, tok.lexeme == "true", "bool")
        elif tok.lexeme == "none":
            node = Literal(tok.span, None, "none")
        elif tok.lexeme == "(":
            inner = self.parse_expr()
            close = self.expect(")")
            node = inner
            node.span = _span(tok.span, close.span) if isinstance(inner, Node) else inner.span
        elif tok.lexeme == "[":
            items = []
            self.skip_newlines()
            if not self.at("]"):
                while True:
                    items.append(self.parse_expr())
                    self.skip_newlines()
                    if self.at(","):
                        self.next()
                        self.skip_newlines()
                        continue
                    break
            close = self.expect("]")
            node = ListLit(_span(tok.span, close.span), items)
        elif tok.lexeme == "match":
            self.i -= 1
            node = self.parse_match()
        elif tok.kind in ("IDENT", "KEYWORD"):
            node = Name(tok.span, tok.lexeme)
        else:
            raise ParseError(f"unexpected token {tok.lexeme!r} in expression", tok.span)
        return self.parse_postfix(node) if tok.lexeme not in ("(", "[") else node


def parse_module(source: str) -> Module:
    """Parse Whisper source (indent and/or brace blocks) into one AST."""
    return _Parser(tokenize(source)).parse_module()


def parse_module_recovering(source: str) -> tuple[Module, list[ParseError]]:
    """Keep good top-level items around invalid agents or an unclosed WGSL tail.

    An unclosed raw shader consumes the tail: a later `fn` could still be WGSL.
    All other syntax errors retain the strict parser's behavior.
    """
    errors: list[ParseError] = []
    module = _Parser(tokenize(source, recover_wgsl=True)).parse_module(errors)
    return module, errors


parse_source = parse_module
