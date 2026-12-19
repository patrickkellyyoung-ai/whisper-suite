"""JS minifier and dead-code tree-shaker for tiny userscripts (WHISP-515)."""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

_HEADER_RE = re.compile(
    r"(//\s*==UserScript==[\s\S]*?//\s*==/UserScript==\s*)",
    re.MULTILINE,
)
_TOP_FN_RE = re.compile(r"^function\s+([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{", re.MULTILINE)


def _split_userscript_header(src: str) -> Tuple[str, str]:
    m = _HEADER_RE.search(src)
    if not m:
        return "", src
    header = m.group(1).strip()
    rest = src[: m.start()] + src[m.end() :]
    return header, rest


def _find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    in_str: Optional[str] = None
    escaped = False
    for i in range(open_idx, len(src)):
        ch = src[i]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def tree_shake_js(
    js_source: str,
    entry_symbols: Optional[Iterable[str]] = None,
) -> str:
    """Remove unreferenced top-level `function name(...) { ... }` definitions."""
    keep: Set[str] = set(entry_symbols or ())
    src = js_source
    changed = True
    while changed:
        changed = False
        for m in _TOP_FN_RE.finditer(src):
            fn_name = m.group(1)
            if fn_name in keep:
                continue
            brace_open = m.end() - 1
            brace_close = _find_matching_brace(src, brace_open)
            if brace_close == -1:
                continue
            outside = src[: m.start()] + src[brace_close + 1 :]
            if not re.search(rf"\b{re.escape(fn_name)}\b", outside):
                src = outside
                changed = True
                break
    return src


def strip_js_comments_and_ws(js_source: str) -> str:
    """Strip comments and collapse redundant whitespace outside string literals."""
    out: List[str] = []
    i = 0
    n = len(js_source)
    in_str: Optional[str] = None
    escaped = False

    while i < n:
        ch = js_source[i]
        if in_str is not None:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue

        if ch in ("'", '"', "`"):
            in_str = ch
            out.append(ch)
            i += 1
            continue

        # Single-line comment
        if ch == "/" and i + 1 < n and js_source[i + 1] == "/":
            nl = js_source.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue

        # Block comment
        if ch == "/" and i + 1 < n and js_source[i + 1] == "*":
            end = js_source.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue

        if ch.isspace():
            if out and not out[-1].isspace():
                out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    collapsed = "".join(out).strip()
    # Tighten spaces around punctuation
    collapsed = re.sub(r"\s*([{}();,:])\s*", r"\1", collapsed)
    return collapsed


def minify_js(
    js_source: str,
    preserve_userscript_header: bool = True,
) -> str:
    header, body = _split_userscript_header(js_source) if preserve_userscript_header else ("", js_source)
    minified_body = strip_js_comments_and_ws(body)
    if header:
        return f"{header}\n{minified_body}"
    return minified_body


def minify_and_shake(
    js_source: str,
    entry_symbols: Optional[Iterable[str]] = None,
    preserve_userscript_header: bool = True,
) -> str:
    header, body = _split_userscript_header(js_source) if preserve_userscript_header else ("", js_source)
    shaken = tree_shake_js(body, entry_symbols=entry_symbols)
    minified = strip_js_comments_and_ws(shaken)
    if header:
        return f"{header}\n{minified}"
    return minified


def main() -> int:
    sample = (
        "// ==UserScript==\n"
        "// @name         Tiny\n"
        "// ==/UserScript==\n"
        "function unusedHelper(x) { return x * 99; }\n"
        "function usedHelper(x) { return x + 1; }\n"
        "// Run main\n"
        "console.log(usedHelper(41));\n"
    )
    out = minify_and_shake(sample)
    assert "// ==UserScript==" in out
    assert "unusedHelper" not in out
    assert "usedHelper" in out
    assert len(out) < len(sample)
    print(f"Shrank {len(sample)} -> {len(out)} bytes")
    print("WHISP-515 JS MINIFY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
