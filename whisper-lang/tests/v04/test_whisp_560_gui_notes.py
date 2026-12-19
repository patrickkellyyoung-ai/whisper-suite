from pathlib import Path


def test_gui_notes_example():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "gui_notes.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "ui.window" in content
    assert "Personal Kanban & Notes" in content
    assert "ui.markdown" in content
    assert len(content.splitlines()) <= 25


if __name__ == "__main__":
    test_gui_notes_example()
    print("WHISP-560_PASS")
