"""Tests for whisper_lang/ecosystem/vscode_ext.py (WHISP2-122-R2).

Covers the manifest (language id, .wh registration, grammar and icon theme wiring),
the grammar's keyword sets against lsp_nav.KEYWORDS, tokenizing specific lines
(comments, escaped strings, numbers, constants, function names, captures), building
the full extension folder, and validate() refusing each broken case: missing file,
wrong manifest extension, mismatched grammar scope, and a grammar that scopes a
keyword wrongly.

Run:  python -I tests\\test_whisp2_122_vscode_ext.py   (prints WHISP2-122-R2 PASS)
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ECO = ROOT / "whisper_lang" / "ecosystem"
if str(ECO) not in sys.path:
    sys.path.insert(0, str(ECO))

import lsp_nav  # noqa: E402
import vscode_ext as ext  # noqa: E402


def scopes_of(line: str) -> dict:
    return {token: scope for scope, token in ext._tokenize(ext.grammar(), line)}


class ManifestTests(unittest.TestCase):
    def test_manifest_registers_whisper_for_wh_files(self):
        language = ext.manifest()["contributes"]["languages"][0]
        self.assertEqual(language["id"], "whisper")
        self.assertEqual(language["extensions"], [".wh"])

    def test_manifest_wires_grammar_and_icon_theme(self):
        contributes = ext.manifest()["contributes"]
        self.assertEqual(contributes["grammars"][0]["scopeName"], ext.SCOPE)
        self.assertEqual(contributes["grammars"][0]["path"], "./syntaxes/whisper.tmLanguage.json")
        self.assertEqual(contributes["iconThemes"][0]["path"], "./icon-theme.json")

    def test_manifest_version_is_semver(self):
        self.assertRegex(ext.manifest()["version"], r"^\d+\.\d+\.\d+$")


class GrammarKeywordTests(unittest.TestCase):
    def test_every_control_word_is_a_real_keyword(self):
        for word in ext.CONTROL_WORDS:
            self.assertIn(word, lsp_nav.KEYWORDS, word)

    def test_constants_are_not_also_control_keywords(self):
        self.assertTrue(set(ext.CONSTANTS).isdisjoint(ext.CONTROL_WORDS))

    def test_grammar_regexes_all_compile_in_python(self):
        for name, rule in ext.grammar()["repository"].items():
            if "match" in rule:
                re.compile(rule["match"])


class TokenizeTests(unittest.TestCase):
    def test_comment_runs_to_end_of_line(self):
        self.assertEqual(scopes_of("# total is 3")["# total is 3"], "comment.line.number-sign.whisper")

    def test_string_with_escape_is_one_string_token(self):
        result = ext._tokenize(ext.grammar(), 'print("a\\"b")')
        self.assertIn(("string.quoted.double.whisper", '"a\\"b"'), result)

    def test_constants_numbers_and_declarations(self):
        found = scopes_of("let flag = true")
        self.assertEqual(found["let"], "keyword.declaration.whisper")
        self.assertEqual(found["true"], "constant.language.whisper")
        self.assertEqual(scopes_of("let n = 42")["42"], "constant.numeric.whisper")

    def test_function_name_before_parenthesis_is_scoped_as_function(self):
        self.assertEqual(scopes_of("fn run() -> i64:")["run"], "entity.name.function.whisper")

    def test_plain_identifier_is_unscoped(self):
        result = ext._tokenize(ext.grammar(), "let total = total")
        unscoped = "".join(token for scope, token in result if scope == "")
        self.assertIn("total = total", unscoped)
        self.assertFalse(any(scope and "total" in token for scope, token in result))

    def test_empty_input_produces_no_tokens(self):
        self.assertEqual(ext._tokenize(ext.grammar(), ""), [])


class BuildAndValidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = ext.build(Path(self.tmp) / "ext")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_build_writes_every_expected_file(self):
        for rel in ("package.json", "syntaxes/whisper.tmLanguage.json", "language-configuration.json",
                    "icon-theme.json", "icons/whisper.svg"):
            self.assertTrue((self.root / rel).exists(), rel)

    def test_written_json_files_parse_and_svg_has_a_root(self):
        for rel in ("package.json", "syntaxes/whisper.tmLanguage.json", "icon-theme.json"):
            json.loads((self.root / rel).read_text(encoding="utf-8"))
        self.assertTrue((self.root / "icons" / "whisper.svg").read_text(encoding="utf-8").startswith("<svg"))

    def test_validate_accepts_a_fresh_build(self):
        ext.validate(self.root)

    def test_validate_refuses_a_missing_file(self):
        (self.root / "icon-theme.json").unlink()
        with self.assertRaises(ext.ExtensionError):
            ext.validate(self.root)

    def test_validate_refuses_a_manifest_without_wh(self):
        path = self.root / "package.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["contributes"]["languages"][0]["extensions"] = [".txt"]
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ext.ExtensionError):
            ext.validate(self.root)

    def test_validate_refuses_a_mismatched_grammar_scope(self):
        path = self.root / "syntaxes" / "whisper.tmLanguage.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["scopeName"] = "source.other"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ext.ExtensionError):
            ext.validate(self.root)

    def test_validate_refuses_a_grammar_that_loses_keyword_scopes(self):
        path = self.root / "syntaxes" / "whisper.tmLanguage.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["repository"]["declaration"]["match"] = r"\bzzz\b"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ext.ExtensionError):
            ext.validate(self.root)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-122-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
