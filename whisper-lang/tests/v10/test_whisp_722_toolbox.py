from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "ide" / "js" / "toolbox.js"


def test_toolbox_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    for widget in ["Button", "Input", "Table", "Chart", "AI Chat"]:
        assert widget in src, f"Missing widget {widget}"
    assert "export function filterToolbox" in src
    assert "export function renderToolbox" in src
    assert "application/whisper-widget" in src


if __name__ == "__main__":
    test_toolbox_exists_and_valid()
    print("WHISP-722 toolbox PASSED")
