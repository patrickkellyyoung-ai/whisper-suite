from pathlib import Path


def test_local_rag_example():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "local_rag.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "ai.rag_answer" in content
    assert "fn main()" in content


if __name__ == "__main__":
    test_local_rag_example()
    print("WHISP-467_PASS")
