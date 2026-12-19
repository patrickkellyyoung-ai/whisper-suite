"""WHISP-633 acceptance: Formatter v2 & Linter v2 run over the full examples corpus."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.formatter_v2 import format_source, is_formatted
from whisper_lang.tools.linter_v2 import lint_source_v2

EXAMPLES = sorted((ROOT / "examples").glob("*.wh"))


def _corpus():
    assert EXAMPLES, "examples corpus is empty"
    return [(p.name, p.read_text(encoding="utf-8")) for p in EXAMPLES]


def test_corpus_has_at_least_five_examples():
    assert len(EXAMPLES) >= 5, f"found {len(EXAMPLES)} examples"


def test_formatter_v2_is_idempotent_on_corpus():
    failures = []
    for name, src in _corpus():
        once = format_source(src)
        if format_source(once) != once:
            failures.append(name + " (not idempotent)")
        if not is_formatted(once):
            failures.append(name + " (is_formatted False after format)")
    assert not failures, failures


def test_linter_v2_runs_on_every_example():
    for name, src in _corpus():
        warnings = lint_source_v2(src)
        assert isinstance(warnings, list), name
        for w in warnings:
            assert getattr(w, "code", None), f"{name}: warning without code"


if __name__ == "__main__":
    test_corpus_has_at_least_five_examples()
    test_formatter_v2_is_idempotent_on_corpus()
    test_linter_v2_runs_on_every_example()
    print("WHISP-633 test_whisp_633_fmt_lint_v2 PASSED 4/4")
