import json
from pathlib import Path


def test_vscode_extension_bundle():
    pkg_path = Path(__file__).resolve().parent.parent.parent / "editors" / "vscode" / "package.json"
    assert pkg_path.exists(), f"Missing {pkg_path}"
    data = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert data["name"] == "whisper-lang"
    assert data["contributes"]["languages"][0]["extensions"] == [".wh"]
    assert data["contributes"]["grammars"][0]["scopeName"] == "source.whisper"
    assert len(data["contributes"]["snippets"]) >= 1


if __name__ == "__main__":
    test_vscode_extension_bundle()
    print("WHISP-612_PASS")
