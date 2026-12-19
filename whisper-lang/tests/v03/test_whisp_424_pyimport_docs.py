from pathlib import Path


def test_pyimport_docs():
    doc_path = Path(__file__).resolve().parent.parent.parent / "docs" / "PYIMPORT.md"
    assert doc_path.exists(), f"Missing {doc_path}"
    content = doc_path.read_text(encoding="utf-8")
    for heading in ("Basic `pyimport`", "py_try", "py_async", "Migrating from Pure Python"):
        assert heading in content


if __name__ == "__main__":
    test_pyimport_docs()
    print("WHISP-424_PASS")
