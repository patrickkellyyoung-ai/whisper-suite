"""Context-aware Whisper completion with stdlib exports and snippets.

The API is deliberately independent of an editor transport so JSON-RPC servers
and tests can share the same deterministic completion results.
"""
from __future__ import annotations

import re
import inspect
from dataclasses import dataclass
from typing import Iterable

from whisper_lang.frontend.parser import ExprStmt, FnDef, ImportStmt, parse_program
from whisper_lang.frontend.stmt_parser import VarDeclStmt
from whisper_lang.stdlib.registry_v2 import StdlibRegistryV2


@dataclass(frozen=True)
class Completion:
    label: str
    kind: str
    detail: str
    insert_text: str
    sort_text: str

    def to_lsp(self) -> dict[str, object]:
        """Return an LSP CompletionItem-like record, using plain text insertion."""
        return {"label": self.label, "kind": self.kind, "detail": self.detail,
                "insertText": self.insert_text, "sortText": self.sort_text,
                "insertTextFormat": 1}


_KEYWORDS = ("fn", "let", "var", "type", "impl", "return", "if", "elif",
             "else", "while", "for", "in", "match", "pyimport", "import",
             "from", "as", "true", "false", "None")
_SNIPPETS = {
    "fn": ("fn ${1:name}(${2:args}) -> ${3:Type}:\n    ${0}", "Function definition"),
    "if": ("if ${1:condition}:\n    ${0}", "If block"),
    "for": ("for ${1:item} in ${2:items}:\n    ${0}", "For loop"),
    "match": ("match ${1:value}:\n    ${0}", "Match block"),
    "agent": ("agent ${1:name}:\n    persona: \"${2:instructions}\"\n    tools: [${3:tool}]\n    ${0}", "Agent declaration"),
    "shader": ("shader ${1:wgsl} {\n${0}\n}", "WGSL shader block"),
}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STDLIB = StdlibRegistryV2()


def _prefix_at(source: str, line: int, character: int) -> tuple[str, str]:
    lines = source.splitlines()
    if line < 0 or line >= max(1, len(lines)):
        raise ValueError("completion line is outside the document")
    raw = lines[line] if lines else ""
    if character < 0 or character > len(raw):
        raise ValueError("completion character is outside the line")
    before = raw[:character]
    match = re.search(r"(std\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*|std\.[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*|)?$", before)
    fragment = match.group(0) if match else ""
    return fragment, before


def _scope_names(source: str, line: int, char: int) -> list[Completion]:
    """Collect declarations visible at the cursor from parser-backed symbols."""
    # A completion request commonly arrives while the current statement is
    # incomplete. Exclude that final line so its unfinished text does not make
    # an otherwise useful parse fail.
    rows = source.splitlines()
    complete_source = "\n".join(rows[:line] + rows[line + 1:]) if rows else source
    try:
        module = parse_program(complete_source)
    except (SyntaxError, ValueError):
        # Retry with only complete preceding lines, preserving earlier scopes.
        complete_source = "\n".join(rows[:line])
        try:
            module = parse_program(complete_source)
        except (SyntaxError, ValueError):
            module = parse_program("")

    entries: dict[str, Completion] = {}
    for struct in module.structs:
        entries[struct.name] = Completion(struct.name, "struct", f"type {struct.name}", struct.name, "20" + struct.name)
        for field in struct.fields:
            entries[field.name] = Completion(field.name, "field", f"{struct.name}.{field.name}: {field.type_name}", field.name, "10" + field.name)
    for fn in module.functions:
        signature = f"fn {fn.name}({', '.join(fn.params)}) -> {fn.return_type or 'void'}"
        entries[fn.name] = Completion(fn.name, "function", signature, fn.name, "20" + fn.name)
        for param in fn.params:
            parsed = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*(.+))?", param)
            if parsed:
                name, ty = parsed.groups()
                entries[name] = Completion(name, "variable", f"parameter {name}: {ty or 'inferred'}", name, "05" + name)
        for statement in fn.body:
            if isinstance(statement, VarDeclStmt):
                ty = statement.type_annotation or "inferred"
                entries[statement.name] = Completion(statement.name, "variable", f"{'var' if statement.mutable else 'let'} {statement.name}: {ty}", statement.name, "05" + statement.name)
            elif isinstance(statement, ImportStmt):
                if statement.alias:
                    name = statement.alias
                    entries[name] = Completion(name, "module", f"module {statement.module}", name, "10" + name)
                elif statement.names:
                    for name in statement.names:
                        entries[name] = Completion(name, "function", f"{statement.module}.{name}", name, "10" + name)
                else:
                    name = statement.module
                    entries[name] = Completion(name, "module", f"module {name}", name, "10" + name)
        declaration = re.search(rf"^\s*fn\s+{re.escape(fn.name)}\s*\(([^)]*)\)", complete_source, re.M)
        if declaration:
            for raw_param in declaration.group(1).split(","):
                parsed = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*(.+))?", raw_param)
                if parsed:
                    name, ty = parsed.groups()
                    entries[name] = Completion(name, "variable", f"parameter {name}: {ty or 'inferred'}", name, "05" + name)
    return list(entries.values())


def _stdlib_items(fragment: str, before: str) -> list[Completion]:
    # `std.<prefix>` completes module names; `std.module.<prefix>` resolves
    # public callables and constants from the same registry used by the runtime.
    std_match = re.search(r"(?:^|\W)std\.([A-Za-z_][A-Za-z0-9_]*)(?:\.([A-Za-z_][A-Za-z0-9_]*))?$", before)
    if not std_match:
        return []
    module_prefix, member_prefix = std_match.groups()
    names = _STDLIB.list_modules()
    module_prefix_only = re.search(r"std\.[A-Za-z_][A-Za-z0-9_]*$", before) is not None
    if member_prefix is None and module_prefix_only:
        prefix = module_prefix or ""
        return [Completion("std." + name, "module", "Whisper standard library module", "std." + name, "00" + name)
                for name in names if name.startswith(prefix)]
    if member_prefix is None:
        return []
    module_name = module_prefix or ""
    try:
        module = _STDLIB.resolve("std." + module_name)
    except (ImportError, ValueError):
        return []
    results = []
    for name in dir(module):
        if name.startswith("_") or not name.startswith(member_prefix or ""):
            continue
        value = getattr(module, name, None)
        if callable(value) and getattr(value, "__module__", None) == module.__name__:
            kind = "function"
            try:
                signature = inspect.signature(value)
                params = list(signature.parameters.values())[:6]
                rendered = ", ".join(str(param) for param in params)
                if len(signature.parameters) > len(params):
                    rendered += ", …"
                detail = f"{module_name}.{name}({rendered})"
            except (TypeError, ValueError):
                detail = f"{module_name}.{name}(…)"
        else:
            # Type aliases and imported helpers are noisy and rarely callable
            # in user code. Keep documented uppercase constants only.
            if not name.isupper():
                continue
            kind, detail = "constant", f"{module_name}.{name}"
        results.append(Completion(name, kind, detail, name, "00" + name))
    return results


def complete(source: str, line: int, character: int, *, limit: int = 100,
             include_snippets: bool = True) -> list[Completion]:
    """Return context-aware completions at a zero-based source position.

    Results include visible declarations, keywords, standard-library modules or
    exports, and snippets when the cursor is at a statement boundary. The list
    is deterministic and bounded to keep editor responses responsive.
    """
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer from 1 through 1000")
    fragment, before = _prefix_at(source, line, character)
    stripped = before.rstrip()
    results = _scope_names(source, line, character)
    std_items = _stdlib_items(fragment, before)
    if std_items:
        results = std_items
    elif re.search(r"(?:^|\W)std\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$", before):
        results = []
    else:
        results.extend(Completion(word, "keyword", "Whisper keyword", word, "30" + word)
                       for word in _KEYWORDS + ("print",))
        if include_snippets and not fragment:
            results.extend(Completion(label + "…", "snippet", detail, text, "40" + label)
                           for label, (text, detail) in _SNIPPETS.items())
    is_std_path = re.search(r"(?:^|\W)std\.[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$", before) is not None
    if fragment and not std_items and not is_std_path:
        results = [item for item in results if item.label.startswith(fragment)]
    # Deduplicate by label while preferring context-local declarations over
    # generic keywords/snippets with the same spelling.
    rank = {"variable": 0, "field": 1, "function": 2, "struct": 2,
            "module": 2, "constant": 2, "keyword": 3, "snippet": 4}
    unique: dict[str, Completion] = {}
    for item in results:
        old = unique.get(item.label)
        if old is None or rank.get(item.kind, 9) < rank.get(old.kind, 9):
            unique[item.label] = item
    ordered = sorted(unique.values(), key=lambda item: (item.sort_text, item.label))
    return ordered[:limit]


def complete_lsp(source: str, line: int, character: int, *, limit: int = 100) -> list[dict[str, object]]:
    """Return JSON-serializable CompletionItem records for an LSP handler."""
    return [item.to_lsp() for item in complete(source, line, character, limit=limit)]


def main() -> int:
    source = "fn greet(name: String) -> String:\n    let message: String = name\n    return message\n"
    items = complete(source, 2, 11)
    assert any(item.label == "message" and item.kind == "variable" for item in items), items
    print("LSP_COMPLETION_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
