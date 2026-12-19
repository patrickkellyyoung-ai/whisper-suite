from pathlib import Path


def test_mini_extension_demo():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "mini_extension.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "@mv3-extension" in content
    assert "count_words" in content
    assert "dom.badge" in content


if __name__ == "__main__":
    test_mini_extension_demo()
    print("WHISP-527_PASS")
