"""Code actions and quick-fixes for `.wh` source (WHISP2-119-R2).

Diagnostics this module reports:
  * unused-let: a `let name` that no later use refers to (uses by lsp_nav's rules).
  * missing-pyimport: `name.attr` where `name` is not a local, a parameter, or a
    `pyimport`ed module in the file.

Quick-fixes (LSP CodeAction shape, kind "quickfix"):
  * "Remove unused let x": deletes the declaration line.
  * "Add pyimport x": inserts `pyimport x` at the top of the file.

Not implemented: a "mut fix". `.wh` has no `mut` keyword (bindings use `let`), so
there is no mutability diagnostic to fix. The ticket's mut fix therefore does not apply.

Edits are LSP TextEdit values; `apply_edits` applies them to the text so tests can
check the result rather than trusting the edit positions alone.

Run `python -I ecosystem\\lsp_actions.py` for the self-check, which prints WHISP2_119_OK.
"""
from __future__ import annotations

import re
import sys
from typing import Optional

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import lsp_nav as nav  # noqa: E402

PASS_TOKEN = "WHISP2_119_OK"
_PYIMPORT = re.compile(r"^\s*pyimport\s+([A-Za-z_][A-Za-z0-9_.]*)")
_FN_HEADER = re.compile(r"^\s*fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(([^)]*)\)")


def _param_names(source: str) -> set[str]:
    names = set()
    for line in source.splitlines():
        match = _FN_HEADER.match(line)
        if match:
            for part in match.group(1).split(","):
                name = part.strip().split(":")[0].strip()
                if name:
                    names.add(name)
    return names


def _imported_modules(source: str) -> set[str]:
    modules = set()
    for line in source.splitlines():
        match = _PYIMPORT.match(line)
        if match:
            modules.add(match.group(1))
    return modules


def diagnose(source: str) -> list[dict]:
    """Diagnostics as dicts: {code, name, line, character, message}."""
    tokens = nav._tokens(source)
    lines = source.splitlines()
    found = []
    definitions = nav._definitions(tokens)
    for name, defs in definitions.items():
        for d in defs:
            if not _is_let(lines, d):
                continue
            refs = nav.find_references(source, d.line, d.start, include_declaration=False)
            if not refs:
                found.append({"code": "unused-let", "name": name, "line": d.line,
                              "character": d.start,
                              "message": f"`{name}` is declared with let but never used"})
    known = _param_names(source) | _imported_modules(source) | set(definitions)
    reported = set()
    for token in tokens:
        if token.name in nav.KEYWORDS or token.name in known or token.name in reported:
            continue
        line_text = lines[token.line]
        after = line_text[token.start + len(token.name): token.start + len(token.name) + 1]
        if after == "." and token.prev != ".":
            reported.add(token.name)
            found.append({"code": "missing-pyimport", "name": token.name, "line": token.line,
                          "character": token.start,
                          "message": f"`{token.name}` is used as a module but never pyimported"})
    return found


def _is_let(lines: list[str], token: nav.Token) -> bool:
    return lines[token.line].lstrip().startswith("let ")


def code_actions(source: str, uri: str = "file:///doc.wh", line: Optional[int] = None) -> list[dict]:
    """Quick-fixes for diagnostics on `line` (all diagnostics when line is None)."""
    actions = []
    for diag in diagnose(source):
        if line is not None and diag["line"] != line:
            continue
        if diag["code"] == "unused-let":
            edit = {"range": {"start": {"line": diag["line"], "character": 0},
                              "end": {"line": diag["line"] + 1, "character": 0}},
                    "newText": ""}
            title = f"Remove unused let {diag['name']}"
        else:
            edit = {"range": {"start": {"line": 0, "character": 0},
                              "end": {"line": 0, "character": 0}},
                    "newText": f"pyimport {diag['name']}\n"}
            title = f"Add pyimport {diag['name']}"
        actions.append({"title": title, "kind": "quickfix", "diagnostic": diag,
                        "edit": {"changes": {uri: [edit]}}})
    return actions


def _offset(text: str, line: int, character: int) -> int:
    lines = text.split("\n")
    if line >= len(lines):
        return len(text)
    return sum(len(l) + 1 for l in lines[:line]) + min(character, len(lines[line]))


def apply_edits(source: str, edits: list[dict]) -> str:
    """Apply LSP TextEdits (non-overlapping) to source text and return the new text."""
    spans = []
    for edit in edits:
        start = _offset(source, edit["range"]["start"]["line"], edit["range"]["start"]["character"])
        end = _offset(source, edit["range"]["end"]["line"], edit["range"]["end"]["character"])
        spans.append((start, end, edit["newText"]))
    spans.sort(reverse=True)
    text = source
    for start, end, new in spans:
        text = text[:start] + new + text[end:]
    return text


def _self_check() -> None:
    source = (
        "fn main() -> i64:\n"
        "    let unused = 5\n"
        "    let total = 3\n"
        "    print(math.sqrt(total))\n"
        "    return total\n"
    )
    codes = sorted(d["code"] for d in diagnose(source))
    assert codes == ["missing-pyimport", "unused-let"], codes
    fixed = apply_edits(source, [a["edit"]["changes"]["file:///doc.wh"][0] for a in code_actions(source)
                                 if a["title"].startswith("Remove")])
    assert "unused" not in fixed and "total" in fixed, fixed
    imported = apply_edits(source, [a["edit"]["changes"]["file:///doc.wh"][0] for a in code_actions(source)
                                    if a["title"].startswith("Add pyimport")])
    assert imported.startswith("pyimport math\n"), imported
    print(PASS_TOKEN + ": .wh quick-fixes remove unused lets and add missing pyimports")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    raise SystemExit("usage: lsp_actions.py")


if __name__ == "__main__":
    raise SystemExit(main())
