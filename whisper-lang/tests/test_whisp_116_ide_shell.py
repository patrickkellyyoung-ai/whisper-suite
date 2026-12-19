from pathlib import Path
import re


def test_ide_standalone_shell_structure():
    html_path = Path(__file__).resolve().parent.parent / "ide" / "index.html"
    assert html_path.exists(), f"Missing {html_path}"
    content = html_path.read_text(encoding="utf-8")

    # Must be a valid HTML shell with editor, file list, and output panel
    assert "<!DOCTYPE html>" in content
    assert 'id="editor"' in content
    assert 'id="file-list"' in content
    assert 'id="output"' in content
    assert 'id="lsp-status"' in content

    # Must invoke external Whisper CLI/LSP bridge, never embed a private compiler
    assert "/api/cli" in content
    assert "WebSocket" in content
    assert not re.search(r"wasm|pyodide|compileWhisper|lexWhisper", content, re.IGNORECASE)


if __name__ == "__main__":
    test_ide_standalone_shell_structure()
    print("WHISP-116_PASS")
