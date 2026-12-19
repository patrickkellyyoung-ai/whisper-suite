from pathlib import Path
import re


def test_ide_independence_v2():
    root = Path(__file__).resolve().parent.parent.parent / "whisper_lang"
    assert root.exists(), f"Missing {root}"
    py_files = list(root.rglob("*.py"))
    assert len(py_files) >= 10
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"^\s*(?:from|import)\s+ide\b", text, re.MULTILINE), (
            f"{py_file} imports ide/ — violates IDE-independence!"
        )


if __name__ == "__main__":
    test_ide_independence_v2()
    print("WHISP-630_PASS")
