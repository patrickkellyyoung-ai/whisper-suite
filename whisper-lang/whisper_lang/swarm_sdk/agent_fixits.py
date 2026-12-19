"""Actionable, stable fix-it suggestions for Whisper compiler diagnostics."""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

PASS_TOKEN = "WH_AGENT_FIXITS_PASS"
_IDENTIFIER = re.compile(r"(?:unknown|unresolved|undefined) (?:name|identifier) ['`\"]?([A-Za-z_]\w*)")
_PY_NAME = re.compile(r"name ['\"]([A-Za-z_]\w*)['\"] is not defined")


@dataclass(frozen=True)
class FixIt:
    code: str
    title: str
    explanation: str
    suggestion: str
    replacement: str | None = None
    confidence: float = 0.85


_RULES = {
    "E101": FixIt("E101", "Unexpected token", "The parser found syntax it cannot place in this expression.",
                   "Check the preceding operator and make sure delimiters are balanced."),
    "E102": FixIt("E102", "Expected a delimiter", "A closing delimiter or separator is missing.",
                   "Match every opening parenthesis, bracket, and brace; add the missing delimiter."),
    "E103": FixIt("E103", "Invalid indentation", "Whisper uses consistent spaces to mark nested blocks.",
                   "Use four spaces per block level and align sibling statements."),
    "E104": FixIt("E104", "Unresolved name", "The name is not defined in the current lexical scope.",
                   "Declare it before use or import it from the module that defines it."),
    "E105": FixIt("E105", "Type mismatch", "The expression does not match the expected type.",
                   "Convert the value explicitly or update the declaration to use the intended type."),
    "E106": FixIt("E106", "Invalid import", "The requested module or imported symbol could not be resolved.",
                   "Check the module path, package initializer, and exported symbol spelling."),
}


def suggest_fix(code: str | None, message: str, *, source_line: str = "",
                known_names: Sequence[str] = ()) -> FixIt:
    """Map known diagnostics to agent-ready advice and add safe typo suggestions."""
    if not isinstance(message, str):
        raise TypeError("message must be text")
    key = str(code or "").strip().upper()
    rule = _RULES.get(key)
    if rule is None:
        lowered = message.casefold()
        if "indent" in lowered or "dedent" in lowered:
            rule = _RULES["E103"]
        elif "import" in lowered or "module" in lowered:
            rule = _RULES["E106"]
        elif "type" in lowered:
            rule = _RULES["E105"]
        elif any(x in lowered for x in ("delimiter", "parenth", "bracket", "expected ')'", "expected ']'")):
            rule = _RULES["E102"]
        elif any(x in lowered for x in ("undefined", "unknown name", "unresolved")):
            rule = _RULES["E104"]
        else:
            rule = FixIt(key or "WH-UNKNOWN", "Compiler error",
                         "The diagnostic does not match a specialized fix-it rule.",
                         "Read the source location and reduce the example to the smallest failing statement.",
                         confidence=0.45)
    unknown = _IDENTIFIER.search(message) or _PY_NAME.search(message)
    replacement = None
    suggestion = rule.suggestion
    confidence = rule.confidence
    if unknown and known_names:
        name = unknown.group(1)
        close = difflib.get_close_matches(name, list(known_names), n=1, cutoff=0.65)
        if close:
            replacement = close[0]
            suggestion = f"Did you mean `{replacement}`? Verify the spelling or declare `{name}` if it is a new binding."
            confidence = 0.96
    if source_line and not isinstance(source_line, str):
        raise TypeError("source_line must be text")
    return FixIt(rule.code, rule.title, rule.explanation, suggestion, replacement, confidence)


def format_fixit(fix: FixIt) -> str:
    if not isinstance(fix, FixIt):
        raise TypeError("fix must be a FixIt")
    return f"help[{fix.code}]: {fix.suggestion}"


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="E104")
    parser.add_argument("--message", default="unresolved name 'pritn'")
    parser.add_argument("--names", default="print,println,printf")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.self_test or not any(flag in raw_args for flag in ("--code", "--message", "--names")):
        import unittest

        class FixitTests(unittest.TestCase):
            def test_stable_codes_and_domain_hints(self):
                self.assertIn("declare it", suggest_fix("E104", "unknown name").suggestion.casefold())
                self.assertIn("four spaces", suggest_fix("E103", "bad indentation").suggestion.casefold())
                self.assertIn("module path", suggest_fix("E106", "missing import").suggestion.casefold())

            def test_fuzzy_name_replacement(self):
                fix = suggest_fix(None, "name 'pritn' is not defined", known_names=["print", "read"])
                self.assertEqual(fix.replacement, "print")
                self.assertGreater(fix.confidence, 0.9)

            def test_unknown_message_still_gets_safe_action(self):
                fix = suggest_fix("E999", "novel runtime issue")
                self.assertIn("smallest failing statement", fix.suggestion)
                self.assertEqual(fix.code, "E999")

            def test_argument_type_validation(self):
                with self.assertRaises(TypeError):
                    suggest_fix("E104", None)
                with self.assertRaises(TypeError):
                    format_fixit({})

        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(FixitTests))
        if not result.wasSuccessful():
            return 1
    else:
        names = [name.strip() for name in args.names.split(",") if name.strip()]
        fix = suggest_fix(args.code, args.message, known_names=names)
        print(json.dumps(asdict(fix), sort_keys=True))
        print(format_fixit(fix))
    print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
