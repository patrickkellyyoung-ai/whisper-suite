from pathlib import Path


def test_web_scripting_docs():
    doc_path = Path(__file__).resolve().parent.parent.parent / "docs" / "WEB_SCRIPTING.md"
    assert doc_path.exists(), f"Missing {doc_path}"
    content = doc_path.read_text(encoding="utf-8")
    for heading in ("Browser JS", "Userscripts", "Bookmarklets", "MV3 Extensions", "DOM Observers"):
        assert heading in content


if __name__ == "__main__":
    test_web_scripting_docs()
    print("WHISP-534_PASS")
