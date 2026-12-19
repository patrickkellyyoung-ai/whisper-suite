from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "CHANGELOG.md"


def test_changelog_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "# Changelog" in src
    assert "[1.0.0]" in src
    assert "### Added" in src
    assert "### Migration Notes" in src


if __name__ == "__main__":
    test_changelog_exists_and_valid()
    print("WHISP-707 CHANGELOG PASSED")
