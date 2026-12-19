import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dom_observer import emit_on_appear_js


def test_dom_observer_codegen():
    js = emit_on_appear_js(".card", "onCardAppear")
    assert "new MutationObserver(scan)" in js
    assert 'document.querySelectorAll(sel)' in js
    assert "onCardAppear(el)" in js


if __name__ == "__main__":
    test_dom_observer_codegen()
    print("WHISP-517_PASS")
