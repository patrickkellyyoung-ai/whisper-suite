"""Source-driven completeness and example checker for the Whisper v2 spec."""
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

from whisper_lang.frontend.lexer import KEYWORDS
from whisper_lang.frontend.unified_parser import parse_module

SPEC_PATH = ROOT / "docs" / "SPEC_V2.md"
PASS_TOKEN = "WHISP2_130_R2_OK"
REQUIRED_SECTIONS = (
    "1. Scope and conformance",
    "2. Source text, tokens, and comments",
    "3. Blocks and declarations",
    "4. Types and expressions",
    "5. Statements and control flow",
    "6. Modules and imports",
    "7. AI-native syntax",
    "8. Embedded shader syntax",
    "9. Lexer, parser, and diagnostics APIs",
    "10. Toolchain surfaces and limits",
)


@dataclass(frozen=True)
class SpecAudit:
    ok: bool
    issues: tuple[str, ...]
    keyword_count: int
    executable_examples: int


def audit_spec(text: str) -> SpecAudit:
    """Check required sections, keyword metadata, and every fenced `.wh` sample."""
    issues: list[str] = []
    headings = re.findall(r"^##\s+(.+?)\s*$", text, re.M)
    for section in REQUIRED_SECTIONS:
        if section not in headings:
            issues.append(f"missing required section: {section}")
    duplicates = sorted({heading for heading in headings if headings.count(heading) > 1})
    issues.extend(f"duplicate section heading: {heading}" for heading in duplicates)

    metadata = re.search(r"^<!--\s*spec-keywords:\s*(.*?)\s*-->\s*$", text, re.M)
    documented: set[str] = set()
    if metadata is None:
        issues.append("missing machine-checkable spec-keywords metadata")
    else:
        words = [word.strip() for word in metadata.group(1).split(",") if word.strip()]
        documented = set(words)
        if len(words) != len(documented):
            issues.append("spec-keywords metadata contains duplicates")
        actual = set(KEYWORDS)
        if documented != actual:
            missing = sorted(actual - documented)
            stale = sorted(documented - actual)
            issues.append(f"keyword metadata drift: missing={missing}, stale={stale}")

    examples = re.findall(r"^```wh\s*\n(.*?)^```\s*$", text, re.M | re.S)
    if not examples:
        issues.append("spec must include at least one executable ```wh example")
    for number, source in enumerate(examples, start=1):
        try:
            parse_module(source)
        except (SyntaxError, ValueError, TypeError) as exc:
            issues.append(f".wh example {number} does not parse: {exc}")
    return SpecAudit(not issues, tuple(issues), len(documented), len(examples))


class SpecV2Tests(unittest.TestCase):
    def test_committed_spec_is_complete_and_examples_parse(self):
        report = audit_spec(SPEC_PATH.read_text(encoding="utf-8"))
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.keyword_count, len(KEYWORDS))
        self.assertGreaterEqual(report.executable_examples, 3)

    def test_keyword_metadata_drift_is_detected(self):
        source = SPEC_PATH.read_text(encoding="utf-8")
        changed = source.replace("spec-keywords:", "spec-keywords: obsolete,")
        report = audit_spec(changed)
        self.assertFalse(report.ok)
        self.assertTrue(any("keyword metadata drift" in issue for issue in report.issues))

    def test_missing_contract_section_and_invalid_example_are_reported(self):
        source = SPEC_PATH.read_text(encoding="utf-8")
        changed = source.replace("## 7. AI-native syntax", "## AI syntax").replace(
            "return left + right", "return left + )"
        )
        report = audit_spec(changed)
        self.assertFalse(report.ok)
        self.assertTrue(any("7. AI-native syntax" in issue for issue in report.issues))
        self.assertTrue(any("does not parse" in issue for issue in report.issues))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC_PATH, help="specification Markdown to audit")
    parser.add_argument("--json", action="store_true", help="print machine-readable audit output")
    args = parser.parse_args(argv)
    try:
        report = audit_spec(args.spec.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        print(f"spec read error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        for issue in report.issues:
            print(f"FAIL: {issue}")
        if report.ok:
            print(f"PASS: {report.keyword_count} lexer keywords and {report.executable_examples} parseable .wh examples")
    if not report.ok:
        return 1
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SpecV2Tests)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
