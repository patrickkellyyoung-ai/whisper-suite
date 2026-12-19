import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.editions import EditionChecker, parse_edition


def test_editions_and_deprecations():
    toml_text = '[package]\nname = "demo"\nedition = "2026"\n'
    edition = parse_edition(toml_text)
    assert edition == "2026"

    checker = EditionChecker(edition)
    warnings = checker.check_source("fn main() { old_print(1) }")
    assert len(warnings) == 1
    assert warnings[0].symbol == "old_print"
    assert warnings[0].replacement == "print"


if __name__ == "__main__":
    test_editions_and_deprecations()
    print("WHISP-234_PASS")
