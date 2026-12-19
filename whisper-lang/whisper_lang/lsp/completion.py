"""WHISP-111: LSP autocomplete & symbol hover."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from whisper_lang.frontend.parser import parse_program
from whisper_lang.frontend.stmt_parser import VarDeclStmt

WHISPER_KEYWORDS = ("fn", "let", "var", "type", "impl", "return", "if", "else", "while", "for", "match", "pyimport")


@dataclass(frozen=True)
class CompletionItem:
    label: str
    kind: str  # "function" | "variable" | "field" | "keyword"
    detail: str


def _collect_symbols(source: str) -> Dict[str, CompletionItem]:
    mod = parse_program(source)
    syms: Dict[str, CompletionItem] = {}

    for st in mod.structs:
        syms[st.name] = CompletionItem(st.name, "struct", f"type {st.name}")
        for f in st.fields:
            syms[f.name] = CompletionItem(f.name, "field", f"{st.name}.{f.name}: {f.type_name}")

    for fn in mod.functions:
        ret = fn.return_type or "void"
        syms[fn.name] = CompletionItem(fn.name, "function", f"fn {fn.name}({', '.join(fn.params)}) -> {ret}")
        for p in fn.params:
            if ":" in p:
                pname, pty = [x.strip() for x in p.split(":", 1)]
                syms[pname] = CompletionItem(pname, "variable", f"param {pname}: {pty}")
        for stmt in fn.body:
            if isinstance(stmt, VarDeclStmt):
                ty = stmt.type_annotation or "inferred"
                syms[stmt.name] = CompletionItem(stmt.name, "variable", f"{'var' if stmt.mutable else 'let'} {stmt.name}: {ty}")

    return syms


def complete_symbols(source: str, prefix: str = "") -> List[CompletionItem]:
    syms = _collect_symbols(source)
    items = list(syms.values()) + [CompletionItem(kw, "keyword", "keyword") for kw in WHISPER_KEYWORDS]
    if prefix:
        items = [it for it in items if it.label.startswith(prefix)]
    return sorted(items, key=lambda it: it.label)


def hover_symbol(source: str, symbol_name: str) -> Optional[str]:
    item = _collect_symbols(source).get(symbol_name)
    return item.detail if item else None
