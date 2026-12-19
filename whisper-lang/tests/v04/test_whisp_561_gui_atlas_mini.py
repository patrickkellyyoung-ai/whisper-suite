from pathlib import Path


def test_gui_atlas_mini():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "gui_atlas_mini.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "ui.window" in content
    assert "ui.table" in content
    assert "ui.terminal" in content
    assert len(content.splitlines()) <= 30


if __name__ == "__main__":
    test_gui_atlas_mini()
    print("WHISP-561_PASS")
