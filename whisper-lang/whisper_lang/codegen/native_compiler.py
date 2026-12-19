"""Full multi-module Whisper (.wh) -> Native Rust -> Standalone .exe Compiler.

Invoked by `whisper build <file.wh> --native` or `whisper build <file.wh> -o <out.exe>`.
Resolves local sibling `.wh` module imports, translates Whisper structs, functions,
typed JSON helpers, Result values, control flow, assertions, and console output into
dependency-free Rust, and compiles a real native executable via `rustc`
(`whisper_lang.codegen.linker.build_executable`).
"""
from __future__ import annotations

import re
from pathlib import Path

from whisper_lang.codegen.linker import build_executable
from whisper_lang.codegen.native_cli_rt import inject_runtime, scan_user_functions, set_user_functions, translate_cli_calls
from whisper_lang.codegen.native_crypto import inject_crypto_runtime, translate_crypto_calls
from whisper_lang.codegen.native_parallel import parallel_loop_closers, parallel_loop_header
from whisper_lang.vm.full_runtime import _normalize_braces_to_indent


class NativeCompileError(Exception):
    """Raised when a Whisper source file cannot be compiled to native Rust."""


_IMPORT_RE = re.compile(r"^(?:import|from)\s+([A-Za-z_]\w*)(?:\s+import\s+.+)?$")
_STRUCT_RE = re.compile(r"^(?:type|struct)\s+([A-Za-z_]\w*)\s*:\s*$")
_FIELD_RE = re.compile(r"^([A-Za-z_]\w*)\s*:\s*([A-Za-z_][\w<>,\s]*)$")
_FN_RE = re.compile(
    r"^(?:pub\s+)?(?:fun|fn)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:->\s*([^:]+))?\s*:\s*$"
)
_VAR_RE = re.compile(
    r"^(let|var|mut)\s+([A-Za-z_]\w*)\s*(?::\s*([^=]+?))?\s*=(?!=)\s*(.+)$"
)
_AUG_RE = re.compile(r"^([A-Za-z_]\w*)\s*(\+=|-=|\*=|/=)\s*(.+)$")
_SIMPLE_ASSIGN_RE = re.compile(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.+)$")
_FOR_RANGE_RE = re.compile(r"^for\s+([A-Za-z_]\w*)\s+in\s+(.+)\.\.(.+)\s*:\s*$")
_FOR_IN_RE = re.compile(r"^for\s+([A-Za-z_]\w*)\s+in\s+(.+)\s*:\s*$")
_PARALLEL_FOR_RANGE_RE = re.compile(r"^parallel\s+for\s+([A-Za-z_]\w*)\s+in\s+(.+?)\s*\.\.\s*(.+?)\s*:\s*$")


def _map_type(wtype: str | None) -> str:
    if not wtype:
        return "i64"
    t = wtype.strip()
    mapping = {
        "Int": "i64",
        "int": "i64",
        "i64": "i64",
        "i32": "i32",
        "Float": "f64",
        "float": "f64",
        "f64": "f64",
        "Bool": "bool",
        "bool": "bool",
        "String": "String",
        "str": "String",
        "Unit": "()",
        "None": "()",
    }
    if t in mapping:
        return mapping[t]
    if t.startswith("List<") and t.endswith(">"):
        return f"Vec<{_map_type(t[5:-1])}>"
    if t.startswith("Result<") and t.endswith(">"):
        inner = t[7:-1]
        parts = [p.strip() for p in inner.split(",", 1)]
        if len(parts) == 2:
            return f"Result<{_map_type(parts[0])}, {_map_type(parts[1])}>"
    return t


def _translate_expr(expr: str, structs: dict[str, list[tuple[str, str]]]) -> str:
    e = translate_cli_calls(expr.strip())  # WHISP-239: argv()/env()/input()/exit() -> runtime calls
    e = translate_crypto_calls(e)  # WHISP-251: crypto.sha256()/sha256_hex()/hex_encode() -> native SHA-256 runtime
    e = re.sub(r"\bTrue\b", "true", e)
    e = re.sub(r"\bFalse\b", "false", e)
    # Translate struct literal calls: Item { name: "Widget", qty: 10 }
    for sname, fields in structs.items():
        brace_pat = re.compile(rf"\b{re.escape(sname)}\s*\{{([^{{}}]*)\}}")
        def _repl_brace(m: re.Match, _s=sname, _f=fields) -> str:
            field_types = dict(_f)
            raw_pairs = [p.strip() for p in m.group(1).split(",") if p.strip()]
            inits = []
            for pair in raw_pairs:
                if ":" in pair:
                    fk, fv = pair.split(":", 1)
                    fk = fk.strip()
                    r_val = _translate_expr(fv.strip(), structs)
                    if field_types.get(fk) == "String" and r_val.startswith('"') and r_val.endswith('"'):
                        r_val = f"{r_val}.to_string()"
                    inits.append(f"{fk}: {r_val}")
            return f"{_s} {{ {', '.join(inits)} }}"
        e = brace_pat.sub(_repl_brace, e)

    # Translate struct constructor calls: Item("Widget", 10, 4.5) -> Item { name: ..., qty: ..., price: ... }
    for sname, fields in structs.items():
        pat = re.compile(rf"\b{re.escape(sname)}\s*\(([^()]*)\)")
        def _repl(m: re.Match, _s=sname, _f=fields) -> str:
            raw_args = [a.strip() for a in m.group(1).split(",") if a.strip()]
            if len(raw_args) != len(_f):
                return m.group(0)
            inits = []
            for (fname, ftype), arg in zip(_f, raw_args):
                r_arg = _translate_expr(arg, structs)
                if ftype == "String" and r_arg.startswith('"') and r_arg.endswith('"'):
                    r_arg = f"{r_arg}.to_string()"
                inits.append(f"{fname}: {r_arg}")
            return f"{_s} {{ {', '.join(inits)} }}"
        e = pat.sub(_repl, e)
    # Translate json_dumps(x) / json.dumps(x) -> x.to_json()
    e = re.sub(r"\b(?:json\.dumps|json_dumps)\s*\(([^()]+)\)", r"(\1).to_json()", e)
    # String literals passed to Ok/Err/String contexts: keep clean
    return e


def _collect_modules(entry_file: Path, seen: set[Path] | None = None) -> list[Path]:
    if seen is None:
        seen = set()
    resolved = entry_file.resolve()
    if resolved in seen:
        return []
    seen.add(resolved)
    order: list[Path] = []
    text = resolved.read_text(encoding="utf-8")
    for raw in text.splitlines():
        m = _IMPORT_RE.match(raw.strip())
        if not m:
            continue
        mod = m.group(1)
        if mod in ("json", "math", "fs", "os", "time", "strings", "collections", "atlas"):
            continue
        for candidate in (
            resolved.parent / f"{mod}.wh",
            resolved.parent / "src" / f"{mod}.wh",
            resolved.parent.parent / "src" / f"{mod}.wh",
        ):
            if candidate.is_file():
                order.extend(_collect_modules(candidate, seen))
                break
    order.append(resolved)
    return order


def compile_whisper_to_rust(entry_file: Path, *, dce: bool = False) -> str:
    """Translate a multi-module Whisper (.wh) program into standalone Rust source."""
    modules = _collect_modules(entry_file)
    set_user_functions(scan_user_functions(m.read_text(encoding="utf-8") for m in modules))  # WHISP-239: user names win
    structs: dict[str, list[tuple[str, str]]] = {}
    rust_structs: list[str] = []
    rust_fns: list[str] = []
    top_level_stmts: list[str] = []
    has_main_fn = False

    for mod_path in modules:
        source = _normalize_braces_to_indent(mod_path.read_text(encoding="utf-8"))
        if dce:
            from whisper_lang.codegen.dce_pass import eliminate_source
            source = eliminate_source(source)
        lines = source.splitlines()
        i = 0
        while i < len(lines):
            raw = lines[i]
            stripped = raw.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                i += 1
                continue
            if _IMPORT_RE.match(stripped) or stripped.startswith("pyimport "):
                i += 1
                continue

            # Struct / type block
            ms = _STRUCT_RE.match(stripped)
            if ms:
                sname = ms.group(1)
                fields: list[tuple[str, str]] = []
                i += 1
                while i < len(lines) and (not lines[i].strip() or lines[i][:1] in (" ", "\t")):
                    fl = lines[i].strip()
                    if fl and not fl.startswith("#"):
                        mf = _FIELD_RE.match(fl)
                        if mf:
                            fields.append((mf.group(1), _map_type(mf.group(2))))
                    i += 1
                structs[sname] = fields
                field_defs = "\n".join(f"    pub {fn}: {ft}," for fn, ft in fields)
                json_parts = []
                for fn, ft in fields:
                    if ft == "String":
                        json_parts.append(f'format!("\\"{fn}\\":\\"{{}}\\"", self.{fn}.replace("\\"", "\\\\\\""))')
                    else:
                        json_parts.append(f'format!("\\"{fn}\\":{{}}", self.{fn})')
                json_join = ", ".join(json_parts)
                rust_structs.append(
                    f"#[derive(Debug, Clone)]\n"
                    f"pub struct {sname} {{\n{field_defs}\n}}\n"
                    f"impl {sname} {{\n"
                    f"    pub fn to_json(&self) -> String {{\n"
                    f"        let parts = vec![{json_join}];\n"
                    f"        format!(\"{{{{{{}}}}}}\", parts.join(\",\"))\n"
                    f"    }}\n"
                    f"}}\n"
                )
                continue

            # Function block
            mf = _FN_RE.match(stripped)
            if mf:
                fname = mf.group(1)
                if fname == "main":
                    has_main_fn = True
                raw_params = [p.strip() for p in mf.group(2).split(",") if p.strip()]
                rust_params = []
                for p in raw_params:
                    if ":" in p:
                        pn, pt = p.split(":", 1)
                        rt = _map_type(pt)
                        if rt in structs:
                            rust_params.append(f"{pn.strip()}: &{rt}")
                        else:
                            rust_params.append(f"{pn.strip()}: {rt}")
                    else:
                        rust_params.append(f"{p}: i64")
                ret_type = _map_type(mf.group(3)) if mf.group(3) else "()"
                body_lines: list[tuple[int, str]] = []
                i += 1
                while i < len(lines):
                    bl = lines[i]
                    if not bl.strip():
                        i += 1
                        continue
                    indent = len(bl) - len(bl.lstrip(" "))
                    if indent == 0:
                        break
                    body_lines.append((indent, bl.strip()))
                    i += 1
                rendered_body = _emit_rust_block(body_lines, structs, ret_type)
                sig_ret = "" if ret_type == "()" else f" -> {ret_type}"
                rust_fns.append(
                    f"fn {fname}({', '.join(rust_params)}){sig_ret} {{\n{rendered_body}}}\n"
                )
                continue

            # Top-level statement (put inside generated main())
            top_level_stmts.append(stripped)
            i += 1

    header = (
        "// Generated by Whisper Lang Native Compiler (whisper build --native)\n"
        "#![allow(unused_variables, unused_mut, dead_code, unused_parens)]\n\n"
    )
    parts = [header]
    parts.extend(rust_structs)
    parts.extend(rust_fns)
    if not has_main_fn:
        body = _emit_rust_block([(4, s) for s in top_level_stmts], structs, "()")
        parts.append(f"fn main() {{\n{body}}}\n")
    return inject_crypto_runtime(inject_runtime("\n".join(parts)))  # WHISP-239 / WHISP-251: runtimes added only when used


def _emit_rust_block(
    lines: list[tuple[int, str]],
    structs: dict[str, list[tuple[str, str]]],
    ret_type: str,
) -> str:
    out: list[str] = []
    indent_stack: list[tuple[int, tuple[str, ...]]] = []
    for indent, s in lines:
        while indent_stack and indent <= indent_stack[-1][0]:
            _block_indent, closes = indent_stack.pop()
            for close in closes:
                out.append("    " * (len(indent_stack) + 1) + close)
        pad = "    " * (len(indent_stack) + 1)
        if s.startswith("#") or s.startswith("//"):
            continue
        if s.startswith("if ") and s.endswith(":"):
            cond = _translate_expr(s[3:-1], structs)
            out.append(f"{pad}if {cond} {{")
            indent_stack.append((indent, ("}",)))
            continue
        if s.startswith("elif ") and s.endswith(":"):
            cond = _translate_expr(s[5:-1], structs)
            out.append(f"{pad}else if {cond} {{")
            indent_stack.append((indent, ("}",)))
            continue
        if s == "else:":
            out.append(f"{pad}else {{")
            indent_stack.append((indent, ("}",)))
            continue
        if s.startswith("while ") and s.endswith(":"):
            cond = _translate_expr(s[6:-1], structs)
            out.append(f"{pad}while {cond} {{")
            indent_stack.append((indent, ("}",)))
            continue
        mpf = _PARALLEL_FOR_RANGE_RE.match(s)
        if mpf:
            variable = mpf.group(1)
            start = _translate_expr(mpf.group(2), structs)
            end = _translate_expr(mpf.group(3), structs)
            out.extend(pad + line for line in parallel_loop_header(variable, start, end))
            indent_stack.extend((indent, (close,)) for close in reversed(parallel_loop_closers()))
            continue
        mfr = _FOR_RANGE_RE.match(s)
        if mfr:
            v, a, b = mfr.group(1), _translate_expr(mfr.group(2), structs), _translate_expr(mfr.group(3), structs)
            out.append(f"{pad}for {v} in {a}..{b} {{")
            indent_stack.append((indent, ("}",)))
            continue
        mfi = _FOR_IN_RE.match(s)
        if mfi:
            v, it = mfi.group(1), _translate_expr(mfi.group(2), structs)
            out.append(f"{pad}for {v} in {it} {{")
            indent_stack.append((indent, ("}",)))
            continue
        if s.startswith("print(") and s.endswith(")"):
            inner = s[6:-1].strip()
            if inner.startswith('"') and inner.endswith('"') and "{" in inner and "}" in inner:
                out.append(f'{pad}println!({inner});')
            else:
                rexpr = _translate_expr(inner, structs)
                out.append(f'{pad}println!("{{}}", {rexpr});')
            continue
        if s.startswith("assert "):
            cond = _translate_expr(s[7:], structs)
            out.append(f"{pad}assert!({cond});")
            continue
        if s == "return":
            out.append(f"{pad}return;")
            continue
        if s.startswith("return "):
            rexpr = _translate_expr(s[7:], structs)
            if ret_type == "String" and rexpr.startswith('"') and rexpr.endswith('"'):
                rexpr = f"{rexpr}.to_string()"
            out.append(f"{pad}return {rexpr};")
            continue
        mv = _VAR_RE.match(s)
        if mv:
            kw, name, ty, val = mv.group(1), mv.group(2), mv.group(3), _translate_expr(mv.group(4), structs)
            mut_kw = "mut " if kw in ("var", "mut") else ""
            if ty:
                rt = _map_type(ty)
                if rt == "String" and val.startswith('"') and val.endswith('"'):
                    val = f"{val}.to_string()"
                out.append(f"{pad}let {mut_kw}{name}: {rt} = {val};")
            else:
                out.append(f"{pad}let {mut_kw}{name} = {val};")
            continue
        ma = _AUG_RE.match(s)
        if ma:
            out.append(f"{pad}{ma.group(1)} {ma.group(2)} {_translate_expr(ma.group(3), structs)};")
            continue
        msa = _SIMPLE_ASSIGN_RE.match(s)
        if msa:
            out.append(f"{pad}let mut {msa.group(1)} = {_translate_expr(msa.group(2), structs)};")
            continue
        out.append(f"{pad}{_translate_expr(s, structs)};")
    while indent_stack:
        _block_indent, closes = indent_stack.pop()
        for close in closes:
            out.append("    " * (len(indent_stack) + 1) + close)
    return "\n".join(out) + "\n"


def build_native_exe(entry_file: str | Path, out_exe: str | Path, *, release: bool = False,
                     dce: bool = False) -> Path:
    """Compile a Whisper `.wh` entry file (and its local imports) to a real native `.exe`."""
    entry = Path(entry_file)
    if not entry.is_file():
        raise NativeCompileError(f"no such file: {entry}")
    rust_src = compile_whisper_to_rust(entry, dce=dce)
    out_abs = build_executable(rust_src, str(out_exe), release=release)
    return Path(out_abs)
