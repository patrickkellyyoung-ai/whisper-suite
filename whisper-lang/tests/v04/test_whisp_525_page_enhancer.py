from pathlib import Path


def test_page_enhancer_userscript():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "page_enhancer.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "==UserScript==" in content
    assert "dom.inject_css" in content
    assert "wh-notes-panel" in content
    assert "dom.on_appear" in content


if __name__ == "__main__":
    test_page_enhancer_userscript()
    print("WHISP-525_PASS")
