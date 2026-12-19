from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "ide" / "js" / "properties_panel.js"


def test_properties_panel_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "PROPERTY_GROUPS" in src
    assert "renderPropertiesPanel" in src
    for key in ["text", "color", "width", "padding", "onClick"]:
        assert key in src, f"Missing property {key}"


if __name__ == "__main__":
    test_properties_panel_exists_and_valid()
    print("WHISP-723 properties_panel PASSED")
