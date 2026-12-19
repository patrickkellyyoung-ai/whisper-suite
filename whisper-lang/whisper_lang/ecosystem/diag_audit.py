"""Audit Whisper compiler diagnostics for stable codes and actionable hints."""
from __future__ import annotations

import argparse
import json
import re
import sys
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.pipeline import check_project

_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
_CODE = re.compile(r"^\s*error\[((?:[A-Z]+[0-9]+|[A-Z]+(?:[-_][A-Z0-9]+)+))\]\s*:", re.M)
_HELP = re.compile(r"^\s*(?:=\s*)?(?:help|hint):[ \t]*(\S[^\n]*)", re.M | re.I)
_ERROR_HEADER = re.compile(r"^\s*error(?:\[[^\]\n]*\])?\s*:", re.M | re.I)


@dataclass(frozen=True)
class Finding:
    file: str
    diagnostic: str
    missing: tuple[str, ...]


def audit_diagnostics(file: str, diagnostics: list[str]) -> list[Finding]:
    findings = []
    for diagnostic in diagnostics:
        rendered = _ESCAPE.sub("", diagnostic).removeprefix(f"{file}: ")
        headers = list(_ERROR_HEADER.finditer(rendered))
        starts = [match.start() for match in headers]
        if not starts or rendered[:starts[0]].strip():
            starts.insert(0, 0)
        for start, end in zip(starts, [*starts[1:], len(rendered)]):
            block = rendered[start:end]
            missing = []
            if not _CODE.search(block):
                missing.append("code")
            if not _HELP.search(block):
                missing.append("fix hint")
            if missing:
                findings.append(Finding(file, block.strip(), tuple(missing)))
    return findings


def audit_sources(sources: dict[str, str]) -> list[Finding]:
    findings = []
    for file, text in sources.items():
        result = check_project({file: text})
        findings.extend(audit_diagnostics(file, result.diagnostics))
    return findings


class AuditTests(unittest.TestCase):
    def test_runs_actual_compiler_and_reports_missing_fields(self):
        broken = "fun broken():\n    let x = @\n"
        result = check_project({"broken.wh": broken})
        self.assertFalse(result.ok)
        self.assertTrue(result.diagnostics)
        findings = audit_sources({"broken.wh": broken, "empty.wh": ""})
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].file, "broken.wh")
        self.assertIn("code", findings[0].missing)
        self.assertIn("fix hint", findings[0].missing)

    def test_colored_rich_output_accepts_a_code_and_hint_per_diagnostic(self):
        passing = "\x1b[31merror[E104]\x1b[0m: unresolved name\n  = help: declare the binding before use"
        failing = "error[E105]: expected a type\n  = help:   "
        self.assertEqual(audit_diagnostics("example.wh", [passing]), [])
        findings = audit_diagnostics("example.wh", [passing + "\n" + failing])
        self.assertEqual([finding.missing for finding in findings], [("fix hint",)])
        self.assertIn("E105", findings[0].diagnostic)

    def test_error_message_text_is_not_mistaken_for_a_code_or_hint(self):
        name = r"C:\src\error.wh"
        findings = audit_diagnostics(name, [f"{name}: expected token 'E104' (hint: missing brace)"])
        self.assertEqual(findings[0].missing, ("code", "fix hint"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if not args.files:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(AuditTests)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            return 1
        print("WHISP2_138_R2_OK")
        return 0
    try:
        sources = {str(path): path.read_text(encoding="utf-8") for path in args.files}
    except (OSError, UnicodeError) as exc:
        print(f"Diagnostic audit: {exc}", file=sys.stderr)
        return 2
    findings = audit_sources(sources)
    print(json.dumps({"files_checked": len(sources), "findings": [asdict(item) for item in findings]}, indent=2))
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
