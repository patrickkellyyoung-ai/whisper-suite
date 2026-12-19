from pathlib import Path


def test_ui_guide_docs():
    doc_path = Path(__file__).resolve().parent.parent.parent / "docs" / "UI_GUIDE.md"
    assert doc_path.exists(), f"Missing {doc_path}"
    content = doc_path.read_text(encoding="utf-8")
    for heading in ("Data Display", "Dialogs & Alerts", "Terminal & Logs", "Responsive Layout", "Desktop System Tray"):
        assert heading in content


if __name__ == "__main__":
    test_ui_guide_docs()
    print("WHISP-564_PASS")
