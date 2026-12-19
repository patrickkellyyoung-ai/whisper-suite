from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "docs" / "SPEC_V1.md"


def test_spec_v1_exists_and_complete():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "# Whisper Programming Language" in src
    assert "## 1. Overview" in src
    assert "## 2. Lexical Structure" in src
    assert "## 3. Type System" in src
    assert "## 4. Functions & Control Flow" in src
    assert "## 5. Modules & Packages" in src
    assert "## 6. Compilation Targets" in src


if __name__ == "__main__":
    test_spec_v1_exists_and_complete()
    print("WHISP-700 SPEC_V1 PASSED")
