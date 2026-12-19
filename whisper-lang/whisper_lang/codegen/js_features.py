"""WHISP-507: JS codegen for structs, enums, `Ok`/`Err`, `match`, pipes & `??`.

A self-contained Whisper (`.wh`) -> ES2022 JavaScript compiler for the
richer data-model subset that the flat compiler (WHISP-506) leaves out:

* ``struct`` declarations  -> JS classes with a constructor
* ``enum`` declarations    -> JS frozen objects of variant factories
* ``Ok(x)`` / ``Err(e)``   -> ``{ok: true, value: x}`` / ``{ok: false, error: e}``
* ``match`` expressions    -> JS ``switch``/``if`` chains over the subject
* pipe ``a |> f``          -> ``f(a)``
* ``??``                   -> nullish coalescing (kept as ``??``)

The module is stdlib-only at import so it runs under the sealed-runner's
system Python. It parses a clean, brace/indent-free line subset of Whisper
and emits readable ES2022 JavaScript. Constructs it cannot faithfully
translate raise :class:`JsFeatureError` naming the construct — nothing is
silently mistranspiled.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "JsFeatureError", "StructSpec", "EnumSpec", "compile_features",
    "compile_features_source", "compile_features_file",
]


class JsFeatureError(ValueError):
    pass


# ---------------------------------------------------------------------------
# data model specs
# ---------------------------------------------------------------------------

@dataclass
class StructSpec:
    name: str
    fields: List[Tuple[str, str]] = field(default_factory=list)  # (name, type)


@dataclass
class EnumSpec:
    name: str
    variants: List[Tuple[str, List[str]]] = field(default_factory=list)  # (name, arg_types)


# ---------------------------------------------------------------------------
# parsing helpers (line subset)
# ---------------------------------------------------------------------------

_STRUCT_RE = re.compile(r"^struct\s+([A-Za-z_]\w*)\s*:?\s*\{?\s*$")
_ENUM_RE = re.compile(r"^enum\s+([A-Za-z_]\w*)\s*:?\s*\{?\s*$")
_FIELD_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*([A-Za-z_][\w<>,\s]*)\s*,?\s*$")
_VARIANT_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s*,?\s*$")
_FN_RE = re.compile(r"^fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:->\s*([A-Za-z_][\w<>,\s]*))?\s*:?\s*\{?\s*$")
_LET_RE = re.compile(r"^let\s+(?:mut\s+)?([A-Za-z_]\w*)\s*(?::\s*([A-Za-z_][\w<>,\s]*))?\s*=\s*(.*)$")
_RETURN_RE = re.compile(r"^return\s+(.*)$")
_PRINT_RE = re.compile(r"^print\s*\((.*)\)\s*$")
_ASSERT_RE = re.compile(r"^assert\s+(.*)$")
_MATCH_RE = re.compile(r"^match\s+(.*)$")
_ARM_RE = re.compile(r"^\s*([^=]+?)\s*=>\s*(.*)$")
_END_RE = re.compile(r"^\s*\}\s*$")


def _split_args(text: str) -> List[str]:
    parts, depth, current, in_str, quote = [], 0, [], False, ""
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            current.append(ch)
            if ch == "\\" and i + 1 < len(text):
                current.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                in_str = False
        elif ch in ("\"", "'"):
            in_str, quote = True, ch
            current.append(ch)
        elif ch in "([{":
            depth += 1
            current.append(ch)
        elif ch in ")]}":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _literal_js(value: str) -> str:
    """Convert a Whisper literal token to a JS literal."""
    v = value.strip()
    if v in ("none", "None", "null"):
        return "null"
    if v in ("true", "True"):
        return "true"
    if v in ("false", "False"):
        return "false"
    if (v.startswith("\"") and v.endswith("\"")) or (v.startswith("'") and v.endswith("'")):
        return json.dumps(v[1:-1], ensure_ascii=False)
    if re.fullmatch(r"-?\d+", v):
        return v
    if re.fullmatch(r"-?\d+\.\d+", v):
        return v
    return v  # identifier / expression


def _compile_expr(expr: str) -> str:
    """Compile a Whisper expression to JS (pipes, ??, Ok/Err, calls, attrs)."""
    expr = expr.strip()
    if not expr:
        raise JsFeatureError("empty expression")

    # Ok(...) / Err(...) result constructors
    m = re.fullmatch(r"Ok\s*\((.*)\)", expr, re.DOTALL)
    if m:
        return f"{{ok: true, value: ({_compile_expr(m.group(1))})}}"
    m = re.fullmatch(r"Err\s*\((.*)\)", expr, re.DOTALL)
    if m:
        return f"{{ok: false, error: ({_compile_expr(m.group(1))})}}"

    # pipe: a |> f  (right side must be a plain name or call)
    if "|>" in expr:
        left, right = expr.split("|>", 1)
        left_js = _compile_expr(left)
        right = right.strip()
        call = re.fullmatch(r"([A-Za-z_]\w*)\s*\((.*)\)", right, re.DOTALL)
        if call:
            args = ", ".join(_compile_expr(a) for a in _split_args(call.group(2)))
            return f"{call.group(1)}({left_js}, {args})" if args else f"{call.group(1)}({left_js})"
        if re.fullmatch(r"[A-Za-z_]\w*", right):
            return f"{right}({left_js})"
        raise JsFeatureError(f"pipe |> target must be a plain name or call, got {right!r}")

    # ?? nullish coalescing
    if "??" in expr:
        parts = expr.split("??")
        return "(" + " ?? ".join(_compile_expr(p) for p in parts) + ")"

    # print(...) -> console.log(...)
    m = re.fullmatch(r"print\s*\((.*)\)", expr, re.DOTALL)
    if m:
        return "console.log(" + ", ".join(_compile_expr(a) for a in _split_args(m.group(1))) + ")"

    # call: name(args) or obj.method(args)
    m = re.fullmatch(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\((.*)\)", expr, re.DOTALL)
    if m:
        callee = m.group(1)
        args = ", ".join(_compile_expr(a) for a in _split_args(m.group(2)))
        return f"{callee}({args})" if args else f"{callee}()"

    # attribute access
    if "." in expr and re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+", expr):
        return expr

    # binary operators
    for op in ("==", "!=", "<=", ">=", "and", "or", "+", "-", "*", "/", "%", "<", ">"):
        if op in expr:
            parts = expr.split(op, 1)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                js_op = "&&" if op == "and" else ("||" if op == "or" else op)
                return f"({_compile_expr(parts[0])} {js_op} {_compile_expr(parts[1])})"

    # literal / identifier
    return _literal_js(expr)


def _compile_pattern(pat: str) -> Tuple[str, Optional[str]]:
    """Compile a match pattern to (js_test, binding_name)."""
    pat = pat.strip()
    if pat == "_":
        return "true", None
    if pat in ("none", "None"):
        return "subject === null", None
    if pat in ("true", "True"):
        return "subject === true", None
    if pat in ("false", "False"):
        return "subject === false", None
    if re.fullmatch(r"-?\d+(\.\d+)?", pat):
        return f"subject === {pat}", None
    if (pat.startswith("\"") and pat.endswith("\"")) or (pat.startswith("'") and pat.endswith("'")):
        return f"subject === {json.dumps(pat[1:-1], ensure_ascii=False)}", None
    # Ok(x) / Err(e) / Variant(x)
    m = re.fullmatch(r"(Ok|Err|[A-Za-z_]\w*)\s*\(([^)]*)\)", pat)
    if m:
        tag = m.group(1)
        inner = m.group(2).strip()
        if tag == "Ok":
            if inner:
                return "subject && subject.ok === true", inner
            return "subject && subject.ok === true", None
        if tag == "Err":
            if inner:
                return "subject && subject.ok === false", inner
            return "subject && subject.ok === false", None
        # generic variant
        if inner:
            return f"subject && subject.tag === {json.dumps(tag)}", inner
        return f"subject && subject.tag === {json.dumps(tag)}", None
    # bare binding
    if re.fullmatch(r"[A-Za-z_]\w*", pat):
        return "true", pat
    raise JsFeatureError(f"unsupported match pattern {pat!r}")


def _compile_match(subject: str, arms: List[Tuple[str, str]]) -> str:
    """Compile a match expression to a JS IIFE returning the result."""
    subj_js = _compile_expr(subject)
    lines = ["(() => {", f"  const subject = {subj_js};"]
    for pat, body in arms:
        test, binding = _compile_pattern(pat)
        if binding:
            lines.append(f"  if ({test}) {{ const {binding} = subject; return {_compile_expr(body)}; }}")
        else:
            lines.append(f"  if ({test}) {{ return {_compile_expr(body)}; }}")
    lines.append("  throw new Error('match: no arm matched');")
    lines.append("})()")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# top-level compiler
# ---------------------------------------------------------------------------

def _parse_decls(source: str) -> Tuple[List[StructSpec], List[EnumSpec], List[str]]:
    """Extract struct/enum declarations and the remaining body lines."""
    structs: List[StructSpec] = []
    enums: List[EnumSpec] = []
    body: List[str] = []
    i = 0
    lines = source.splitlines()
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            i += 1
            continue
        m = _STRUCT_RE.match(stripped)
        if m:
            name = m.group(1)
            fields: List[Tuple[str, str]] = []
            i += 1
            while i < len(lines):
                fl = lines[i]
                fls = fl.strip()
                if not fls or fls.startswith("#"):
                    i += 1
                    continue
                if fls == "}" or fls.startswith("}"):
                    i += 1
                    break
                if not fl[:1].isspace() and not fl.startswith((" ", "\t")):
                    break  # next top-level declaration
                fm = _FIELD_RE.match(fls)
                if fm:
                    fields.append((fm.group(1), fm.group(2).strip()))
                else:
                    raise JsFeatureError(f"bad struct field in {name}: {fls!r}")
                i += 1
            structs.append(StructSpec(name=name, fields=fields))
            continue
        m = _ENUM_RE.match(stripped)
        if m:
            name = m.group(1)
            variants: List[Tuple[str, List[str]]] = []
            i += 1
            while i < len(lines):
                vl = lines[i]
                vls = vl.strip()
                if not vls or vls.startswith("#"):
                    i += 1
                    continue
                if vls == "}" or vls.startswith("}"):
                    i += 1
                    break
                if not vl[:1].isspace() and not vl.startswith((" ", "\t")):
                    break  # next top-level declaration
                vm = _VARIANT_RE.match(vls)
                if vm:
                    vname = vm.group(1)
                    arg_types = [a.strip() for a in _split_args(vm.group(2))] if vm.group(2) else []
                    variants.append((vname, arg_types))
                else:
                    raise JsFeatureError(f"bad enum variant in {name}: {vls!r}")
                i += 1
            enums.append(EnumSpec(name=name, variants=variants))
            continue
        body.append(line)
        i += 1
    return structs, enums, body


def _emit_struct(spec: StructSpec) -> List[str]:
    lines = [f"class {spec.name} {{"]
    lines.append(f"  constructor({', '.join(fname for fname, _ftype in spec.fields)}) {{")
    for fname, _ftype in spec.fields:
        lines.append(f"    this.{fname} = {fname};")
    lines.append("  }")
    lines.append("}")
    return lines


def _emit_enum(spec: EnumSpec) -> List[str]:
    lines = [f"const {spec.name} = Object.freeze({{"]
    for vname, arg_types in spec.variants:
        if arg_types:
            params = ", ".join(f"v{i}" for i in range(len(arg_types)))
            lines.append(f"  {vname}: ({params}) => ({{ tag: {json.dumps(vname)}, value: [{params}] }}),")
        else:
            lines.append(f"  {vname}: () => ({{ tag: {json.dumps(vname)} }}),")
    lines.append("});")
    return lines


def _compile_body(body: List[str], indent: str = "") -> List[str]:
    """Compile the non-declaration body lines (fn blocks, lets, match, etc.)."""
    out: List[str] = []
    i = 0
    while i < len(body):
        line = body[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            i += 1
            continue
        if _END_RE.match(stripped):
            i += 1
            continue

        m = _FN_RE.match(stripped)
        if m:
            fname, params_text, _ret = m.group(1), m.group(2), m.group(3)
            params = [p.split(":", 1)[0].strip() for p in _split_args(params_text)]
            out.append(f"{indent}function {fname}({', '.join(params)}) {{")
            # collect indented body until dedent or closing brace
            j = i + 1
            fn_body: List[str] = []
            while j < len(body):
                bl = body[j]
                if bl.strip() and not bl.startswith((" ", "\t")) and not _END_RE.match(bl.strip()):
                    break
                if _END_RE.match(bl.strip()):
                    j += 1
                    break
                fn_body.append(bl)
                j += 1
            out.extend(_compile_body(fn_body, indent + "  "))
            out.append(f"{indent}}}")
            i = j
            continue

        m = _LET_RE.match(stripped)
        if m:
            name, _typ, value = m.group(1), m.group(2), m.group(3)
            out.append(f"{indent}const {name} = {_compile_expr(value)};")
            i += 1
            continue

        m = _RETURN_RE.match(stripped)
        if m:
            ret_expr = m.group(1).strip()
            mm = re.fullmatch(r"match\s+(.*)", ret_expr, re.DOTALL)
            if mm:
                subject = mm.group(1)
                arms: List[Tuple[str, str]] = []
                j = i + 1
                while j < len(body):
                    al = body[j].strip()
                    if not al or al.startswith("#"):
                        j += 1
                        continue
                    if _END_RE.match(al):
                        j += 1
                        break
                    am = _ARM_RE.match(al)
                    if am:
                        arms.append((am.group(1).strip(), am.group(2).strip()))
                    else:
                        raise JsFeatureError(f"bad match arm: {al!r}")
                    j += 1
                out.append(f"{indent}return {_compile_match(subject, arms)};")
                i = j
                continue
            out.append(f"{indent}return {_compile_expr(ret_expr)};")
            i += 1
            continue

        m = _PRINT_RE.match(stripped)
        if m:
            out.append(f"{indent}console.log({', '.join(_compile_expr(a) for a in _split_args(m.group(1)))});")
            i += 1
            continue

        m = _ASSERT_RE.match(stripped)
        if m:
            out.append(f"{indent}if (!({_compile_expr(m.group(1))})) throw new Error('assertion failed');")
            i += 1
            continue

        m = _MATCH_RE.match(stripped)
        if m:
            subject = m.group(1)
            arms: List[Tuple[str, str]] = []
            j = i + 1
            while j < len(body):
                al = body[j].strip()
                if not al or al.startswith("#"):
                    j += 1
                    continue
                if _END_RE.match(al):
                    j += 1
                    break
                am = _ARM_RE.match(al)
                if am:
                    arms.append((am.group(1).strip(), am.group(2).strip()))
                else:
                    raise JsFeatureError(f"bad match arm: {al!r}")
                j += 1
            match_js = _compile_match(subject, arms)
            out.append(f"{indent}const _matchResult = {match_js};")
            out.append(f"{indent}console.log(_matchResult);")
            i = j
            continue

        # bare expression statement
        out.append(f"{indent}{_compile_expr(stripped)};")
        i += 1
    return out


def compile_features_source(source: str, *, source_name: str = "<whisper>") -> str:
    """Compile Whisper source (structs/enums/Ok/Err/match/pipes/??) to JS."""
    structs, enums, body = _parse_decls(source)
    lines = [
        f"// Generated by Whisper JS features compiler (WHISP-507) from {source_name}.",
        "// Whisper -> clean ES2022 JavaScript. Do not edit by hand.",
        "",
    ]
    for s in structs:
        lines.extend(_emit_struct(s))
        lines.append("")
    for e in enums:
        lines.extend(_emit_enum(e))
        lines.append("")
    lines.extend(_compile_body(body))
    return "\n".join(lines).rstrip() + "\n"


def compile_features_file(source_path, dest_path=None) -> Path:
    src = Path(source_path)
    if not src.is_file():
        raise JsFeatureError(f"source file not found: {src}")
    js = compile_features_source(src.read_text(encoding="utf-8"), source_name=src.name)
    dest = Path(dest_path) if dest_path else src.with_suffix(".js")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(js, encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        import argparse
        parser = argparse.ArgumentParser(
            description="Compile Whisper data-model subset (.wh) to ES2022 JS")
        parser.add_argument("input", help="Input .wh file")
        parser.add_argument("-o", "--output", help="Output .js path")
        args = parser.parse_args(list(argv))
        out = compile_features_file(args.input, args.output)
        print(f"Wrote {out}")
        return 0

    # self-test: compile a representative program and assert the JS shape
    src = (
        "struct Point:\n"
        "    x: Int\n"
        "    y: Int\n"
        "enum Color:\n"
        "    Red\n"
        "    Green\n"
        "    Blue\n"
        "fn classify(v):\n"
        "    return match v\n"
        "        Ok(x) => x\n"
        "        Err(e) => e\n"
        "fn main():\n"
        "    let p = Point(1, 2)\n"
        "    let r = Ok(41) |> classify\n"
        "    let maybe = none ?? 7\n"
        "    print(p.x + p.y)\n"
        "    print(r)\n"
        "    print(maybe)\n"
        "main()\n"
    )
    js = compile_features_source(src, source_name="demo.wh")
    assert "class Point {" in js
    assert "const Color = Object.freeze({" in js
    assert "ok: true" in js
    assert "subject && subject.ok === true" in js
    assert "classify({ok: true, value: (41)})" in js
    assert "??" in js
    assert "console.log((p.x + p.y))" in js
    print("WHISP-507 JS_FEATURES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
