from pathlib import Path


def test_flagship_userscript_example():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "flagship_userscript.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "==UserScript==" in content
    assert "dom.inject_css" in content
    assert "dom.on_appear" in content
    assert "Whisper Enhanced" in content


if __name__ == "__main__":
    test_flagship_userscript_example()
    print("WHISP-693_PASS")
