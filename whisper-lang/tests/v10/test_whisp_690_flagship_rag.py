from pathlib import Path


def test_flagship_rag_example():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "flagship_rag.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "docs.load_directory" in content
    assert "ai.rag_answer" in content
    assert "privacy=local" in content
    assert "ui.window" in content


if __name__ == "__main__":
    test_flagship_rag_example()
    print("WHISP-690_PASS")
