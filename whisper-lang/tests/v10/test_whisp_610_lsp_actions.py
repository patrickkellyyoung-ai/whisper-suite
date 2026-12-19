import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.lsp_actions import quick_fix_unused_var, rename_symbol


def test_lsp_actions():
    src = "fn foo() -> i64 { return 1 }\nfn main() -> i64 { return foo() }\n"
    res = rename_symbol(src, "foo", "bar")
    assert len(res["edits"]) == 2
    assert "fn bar()" in res["text"] and "return bar()" in res["text"]

    fixed = quick_fix_unused_var("let temp = 5\n", "temp")
    assert fixed == "let _temp = 5\n"


if __name__ == "__main__":
    test_lsp_actions()
    print("WHISP-610_PASS")
