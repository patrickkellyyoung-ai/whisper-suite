"""VS Code extension for Whisper Lang: manifest, TextMate grammar and icon theme (WHISP2-122-R2).

`build(out_dir)` writes a complete extension folder:
  package.json                         manifest: language id "whisper", .wh files,
                                       grammar, icon theme contribution
  syntaxes/whisper.tmLanguage.json     TextMate grammar, scope source.whisper
  icons/whisper.svg                    file icon
  icon-theme.json                      file icon theme mapping .wh to that icon
  language-configuration.json          comment and bracket rules

`validate(out_dir)` checks the files structurally and runs the grammar's patterns
(Python `re`, an approximation of the Oniguruma engine VS Code uses) over a sample
program, asserting the scope each token receives. The approximation is stated: the
grammar is verified to tokenize in Python, not inside VS Code itself.

Keywords come from lsp_nav.KEYWORDS, so the grammar and the navigator agree on
what a keyword is.

Run `python -I ecosystem\\vscode_ext.py` for the self-check, which builds into a
temporary folder, validates it, and prints WHISP2_122_OK.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lsp_nav  # noqa: E402

PASS_TOKEN = "WHISP2_122_OK"
PUBLISHER = "whisper-lang"
NAME = "whisper-lang"
VERSION = "2.0.0"
SCOPE = "source.whisper"
CONTROL_WORDS = ["if", "elif", "else", "while", "for", "in", "return", "assert", "and", "or", "not"]
DECLARATION_WORDS = ["fn", "let"]
MODULE_WORDS = ["pyimport", "import", "from"]
CONSTANTS = ["true", "false", "None"]
BUILTIN_TYPES = ["int", "float", "str", "bool", "print"]

SAMPLE = (
    "# a comment\n"
    "pyimport math\n"
    "fn main() -> i64:\n"
    "    let total = 3\n"
    "    if total > 2:\n"
    "        print(\"big\")\n"
    "    return total\n"
)


class ExtensionError(ValueError):
    """Raised when the extension cannot be built or fails validation."""


def _alternation(words: list[str]) -> str:
    return r"\b(" + "|".join(words) + r")\b"


def grammar() -> dict:
    keywords = sorted(set(lsp_nav.KEYWORDS) - set(CONSTANTS) - set(BUILTIN_TYPES))
    return {
        "$schema": "https://raw.githubusercontent.com/martinring/tmlanguage/master/tmlanguage.json",
        "name": "Whisper Lang",
        "scopeName": SCOPE,
        "patterns": [
            {"include": "#comment"},
            {"include": "#string"},
            {"include": "#constant"},
            {"include": "#declaration"},
            {"include": "#module"},
            {"include": "#control"},
            {"include": "#builtin"},
            {"include": "#number"},
            {"include": "#function-call"},
        ],
        "repository": {
            "comment": {"name": "comment.line.number-sign.whisper", "match": "#.*$"},
            "string": {"name": "string.quoted.double.whisper", "begin": "\"", "end": "(?<!\\\\)\"",
                       "patterns": [{"name": "constant.character.escape.whisper", "match": "\\\\."}]},
            "constant": {"name": "constant.language.whisper", "match": _alternation(CONSTANTS)},
            "declaration": {"name": "keyword.declaration.whisper", "match": _alternation(DECLARATION_WORDS)},
            "module": {"name": "keyword.other.import.whisper", "match": _alternation(MODULE_WORDS)},
            "control": {"name": "keyword.control.whisper", "match": _alternation(
                [w for w in keywords if w in CONTROL_WORDS])},
            "builtin": {"name": "support.type.whisper", "match": _alternation(BUILTIN_TYPES)},
            "number": {"name": "constant.numeric.whisper", "match": r"\b[0-9]+\b"},
            "function-call": {"match": r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?=\()",
                              "captures": {"1": {"name": "entity.name.function.whisper"}}},
        },
    }


def language_configuration() -> dict:
    return {
        "comments": {"lineComment": "#"},
        "brackets": [["(", ")"], ["[", "]"], ["{", "}"]],
        "autoClosingPairs": [{"open": "(", "close": ")"}, {"open": "[", "close": "]"},
                             {"open": "{", "close": "}"}, {"open": "\"", "close": "\"", "notIn": ["string"]}],
        "surroundingPairs": [["(", ")"], ["[", "]"], ["\"", "\""]],
    }


def manifest() -> dict:
    return {
        "name": NAME,
        "displayName": "Whisper Lang",
        "description": "Language support for Whisper Lang (.wh): syntax highlighting, icons.",
        "version": VERSION,
        "publisher": PUBLISHER,
        "engines": {"vscode": "^1.80.0"},
        "categories": ["Programming Languages"],
        "contributes": {
            "languages": [{
                "id": "whisper",
                "aliases": ["Whisper Lang", "whisper"],
                "extensions": [".wh"],
                "configuration": "./language-configuration.json",
                "icon": {"light": "./icons/whisper.svg", "dark": "./icons/whisper.svg"},
            }],
            "grammars": [{"language": "whisper", "scopeName": SCOPE,
                          "path": "./syntaxes/whisper.tmLanguage.json"}],
            "iconThemes": [{"id": "whisper-icons", "label": "Whisper Lang Icons",
                            "path": "./icon-theme.json"}],
        },
    }


ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">'
    '<rect x="1" y="1" width="14" height="14" rx="3" fill="#2b6cb0"/>'
    '<text x="8" y="11.5" font-size="8" font-family="Arial" text-anchor="middle" fill="#ffffff">wh</text>'
    "</svg>\n"
)


def icon_theme() -> dict:
    return {
        "iconDefinitions": {"whisper-file": {"iconPath": "./icons/whisper.svg"}},
        "fileExtensions": {"wh": "whisper-file"},
    }


def build(out_dir: str | Path) -> Path:
    root = Path(out_dir)
    (root / "syntaxes").mkdir(parents=True, exist_ok=True)
    (root / "icons").mkdir(parents=True, exist_ok=True)
    files = {
        "package.json": manifest(),
        "syntaxes/whisper.tmLanguage.json": grammar(),
        "language-configuration.json": language_configuration(),
        "icon-theme.json": icon_theme(),
    }
    for rel, data in files.items():
        (root / rel).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (root / "icons" / "whisper.svg").write_text(ICON_SVG, encoding="utf-8")
    return root


def _tokenize(grammar_doc: dict, text: str) -> list[tuple[str, str]]:
    """Scan `text` with the grammar's top-level patterns; returns (scope, token) pairs."""
    repo = grammar_doc["repository"]
    order = [repo[ref["include"].lstrip("#")] for ref in grammar_doc["patterns"]]
    out = []
    pos = 0
    while pos < len(text):
        best = None
        for rule in order:
            if "begin" in rule:
                match = re.compile(re.escape(rule["begin"])).search(text, pos)
                pattern_kind = "string"
            elif "match" in rule:
                match = re.compile(rule["match"], re.MULTILINE).search(text, pos)
                pattern_kind = "match"
            else:
                continue
            if match and (best is None or match.start() < best[0].start()):
                best = (match, rule, pattern_kind)
        if best is None:
            out.append(("", text[pos:]))
            break
        match, rule, kind = best
        if match.start() > pos:
            out.append(("", text[pos:match.start()]))
        if kind == "string":
            end = re.compile(rule["end"]).search(text, match.end())
            stop = end.end() if end else len(text)
            out.append((rule["name"], text[match.start():stop]))
            pos = stop
        elif "captures" in rule:
            start, end = match.span(1)
            if start > pos:
                out.append(("", text[pos:start]))
            out.append((rule["captures"]["1"]["name"], text[start:end]))
            pos = end
        else:
            out.append((rule.get("name", ""), match.group(0)))
            pos = match.end() if match.end() > match.start() else match.start() + 1
    return [(scope, token) for scope, token in out if token]


def validate(out_dir: str | Path) -> None:
    root = Path(out_dir)
    try:
        pkg = json.loads((root / "package.json").read_text(encoding="utf-8"))
        gram = json.loads((root / "syntaxes" / "whisper.tmLanguage.json").read_text(encoding="utf-8"))
        json.loads((root / "language-configuration.json").read_text(encoding="utf-8"))
        json.loads((root / "icon-theme.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtensionError(f"extension file missing or invalid: {exc}") from exc
    language = pkg["contributes"]["languages"][0]
    if language["id"] != "whisper" or ".wh" not in language["extensions"]:
        raise ExtensionError("manifest does not register .wh under language id whisper")
    if pkg["contributes"]["grammars"][0]["scopeName"] != gram["scopeName"]:
        raise ExtensionError("manifest grammar scope does not match the grammar file")
    if not (root / "icons" / "whisper.svg").exists():
        raise ExtensionError("icon file is missing")
    scopes = {token: scope for scope, token in _tokenize(gram, SAMPLE)}
    expectations = {
        "# a comment": "comment.line.number-sign.whisper",
        "pyimport": "keyword.other.import.whisper",
        "fn": "keyword.declaration.whisper",
        "let": "keyword.declaration.whisper",
        "if": "keyword.control.whisper",
        "return": "keyword.control.whisper",
        "print": "support.type.whisper",
        "main": "entity.name.function.whisper",
    }
    for token, scope in expectations.items():
        if scopes.get(token) != scope:
            raise ExtensionError(f"token {token!r} got scope {scopes.get(token)!r}, expected {scope!r}")
    if '"big"' not in scopes or scopes['"big"'] != "string.quoted.double.whisper":
        raise ExtensionError("string literal was not scoped as a string")


def _self_check() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = build(Path(tmp) / "whisper-ext")
        validate(root)
        pkg = json.loads((root / "package.json").read_text(encoding="utf-8"))
        assert pkg["contributes"]["iconThemes"][0]["id"] == "whisper-icons"
    print(PASS_TOKEN + ": extension manifest, grammar, and icon theme built and validated")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if len(args) == 2 and args[0] == "build":
        build(args[1])
        validate(args[1])
        print(f"built and validated {args[1]}")
        return 0
    raise SystemExit("usage: vscode_ext.py [build OUT_DIR]")


if __name__ == "__main__":
    raise SystemExit(main())
