import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.match_exhaust import analyze_match


def test_match_exhaustiveness_and_unreachable():
    ok_res = analyze_match("Result", ["Ok", "Err"])
    assert ok_res.exhaustive and ok_res.missing_variants == [] and ok_res.unreachable_arms == []

    missing_res = analyze_match("Option", ["Some"])
    assert not missing_res.exhaustive
    assert missing_res.missing_variants == ["None"]

    shadowed = analyze_match("Result", ["Ok", "_", "Err"])
    assert shadowed.exhaustive
    assert shadowed.unreachable_arms == [2]


if __name__ == "__main__":
    test_match_exhaustiveness_and_unreachable()
    print("WHISP-205_PASS")
