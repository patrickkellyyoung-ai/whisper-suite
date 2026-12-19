"""WHISP-202: Full-language static validator (`whisper check`)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass(frozen=True)
class CheckDiagnostic:
    line: int
    code: str
    message: str


@dataclass
class CheckResult:
    ok: bool
    diagnostics: List[CheckDiagnostic] = field(default_factory=list)


_KEYWORDS = {
    "fn", "let", "mut", "struct", "enum", "trait", "impl", "if", "else",
    "for", "in", "while", "return", "pub", "pyimport", "import", "true",
    "false", "null", "Ok", "Err", "Some", "None", "print", "len", "str",
    "i64", "f64", "bool", "void",
}


class FullChecker:
    """Validates functions, structs, imports, arity, and undefined names inside all blocks."""

    def check(self, source: str) -> CheckResult:
        diags: List[CheckDiagnostic] = []
        lines = source.splitlines()

        # 1. Brace/paren balance check
        brace_depth = 0
        paren_depth = 0
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            brace_depth += code.count("{") - code.count("}")
            paren_depth += code.count("(") - code.count(")")
            if brace_depth < 0 or paren_depth < 0:
                diags.append(CheckDiagnostic(idx, "E0001", "Unmatched closing delimiter"))
                return CheckResult(ok=False, diagnostics=diags)
        if brace_depth != 0 or paren_depth != 0:
            diags.append(CheckDiagnostic(len(lines) or 1, "E0002", "Unclosed delimiter in source"))
            return CheckResult(ok=False, diagnostics=diags)

        # 2. Collect top-level functions, structs, imports
        fn_arity: Dict[str, int] = {}
        structs: Set[str] = set()
        imports: Set[str] = set()

        fn_re = re.compile(r"^\s*(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
        struct_re = re.compile(r"^\s*(?:pub\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)")
        imp_re = re.compile(r"^\s*(?:pyimport|import)\s+([A-Za-z_][A-Za-z0-9_]*)")

        for raw in lines:
            code = raw.split("//", 1)[0]
            if m := fn_re.match(code):
                name = m.group(1)
                params_str = m.group(2).strip()
                params = [p.strip() for p in params_str.split(",") if p.strip()] if params_str else []
                fn_arity[name] = len(params)
            elif m := struct_re.match(code):
                structs.add(m.group(1))
            elif m := imp_re.match(code):
                imports.add(m.group(1))

        # 3. Validate bodies: undefined names & call arity
        known_globals = set(fn_arity.keys()) | structs | imports | _KEYWORDS
        scope_stack: List[Set[str]] = []
        let_re = re.compile(r"^\s*let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\b")
        for_re = re.compile(r"^\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b")
        call_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)")
        ident_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")

        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0].strip()
            if not code:
                continue

            if m := fn_re.match(code):
                params_str = m.group(2).strip()
                param_names = set()
                if params_str:
                    for p in params_str.split(","):
                        pname = p.strip().split(":")[0].strip()
                        if pname:
                            param_names.add(pname)
                scope_stack.append(param_names)
                continue

            if code.endswith("{"):
                scope_stack.append(set())

            if m := let_re.match(code):
                if scope_stack:
                    scope_stack[-1].add(m.group(1))
            elif m := for_re.match(code):
                if scope_stack:
                    scope_stack[-1].add(m.group(1))

            # Check calls for arity
            for cm in call_re.finditer(code):
                callee = cm.group(1)
                args_str = cm.group(2).strip()
                argc = len([a for a in args_str.split(",") if a.strip()]) if args_str else 0
                if callee in fn_arity and fn_arity[callee] != argc:
                    diags.append(
                        CheckDiagnostic(
                            idx,
                            "E0003",
                            f"Arity mismatch for '{callee}': expected {fn_arity[callee]}, got {argc}",
                        )
                    )

            # Check identifiers inside function bodies
            if scope_stack and not code.startswith(("struct ", "import ", "pyimport ")):
                locals_set = set().union(*scope_stack)
                cleaned = re.sub(r'"[^"]*"', "", code)
                for im in ident_re.finditer(cleaned):
                    ident = im.group(1)
                    if ident not in known_globals and ident not in locals_set:
                        # Skip struct field access like item.qty
                        start = im.start()
                        if start > 0 and cleaned[start - 1] == ".":
                            continue
                        diags.append(CheckDiagnostic(idx, "E0004", f"Undefined name '{ident}'"))

            if code == "}" and scope_stack:
                scope_stack.pop()

        return CheckResult(ok=len(diags) == 0, diagnostics=diags)
