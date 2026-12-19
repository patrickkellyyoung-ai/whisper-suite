from pathlib import Path


def test_whisper_spec_coverage():
    spec_path = Path(__file__).resolve().parent.parent / "docs" / "SPEC.md"
    assert spec_path.exists(), f"Missing {spec_path}"
    content = spec_path.read_text(encoding="utf-8")
    for section in (
        "Lexical Rules",
        "Indentation",
        "Expressions & Types",
        "Ownership",
        "pyimport",
        "Execution Model",
    ):
        assert section in content, f"Missing section: {section}"


if __name__ == "__main__":
    test_whisper_spec_coverage()
    print("WHISP-001_PASS")
