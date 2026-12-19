import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_explain import explain_file, explain_source


def test_ai_explain():
    src = "struct Point { x: i64 }\nfn main() -> i64 { return 0 }\n"
    summary = explain_source(src)
    assert "Point" in summary and "main" in summary

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "demo.wh"
        p.write_text(src, encoding="utf-8")
        custom = explain_file(p, ai_fn=lambda s: f"ATLAS:{len(s)}")
        assert custom.startswith("ATLAS:")


if __name__ == "__main__":
    test_ai_explain()
    print("WHISP-376_PASS")
