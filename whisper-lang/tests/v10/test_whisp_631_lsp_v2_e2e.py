"""WHISP-631 real stdio JSON-RPC end-to-end coverage for LSP v2 navigation."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _packet(method: str, params=None, identifier=None) -> dict:
    value = {"jsonrpc": "2.0", "method": method, "params": {} if params is None else params}
    if identifier is not None:
        value["id"] = identifier
    return value


def _frame(value: dict) -> bytes:
    body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _decode(stream: bytes) -> list[dict]:
    messages = []
    offset = 0
    while offset < len(stream):
        boundary = stream.find(b"\r\n\r\n", offset)
        assert boundary >= 0, "LSP output ended inside headers"
        headers = stream[offset:boundary].decode("ascii").split("\r\n")
        lengths = [line.split(":", 1)[1].strip() for line in headers
                   if line.lower().startswith("content-length:")]
        assert len(lengths) == 1 and lengths[0].isdigit(), headers
        size = int(lengths[0])
        start, end = boundary + 4, boundary + 4 + size
        assert end <= len(stream), "LSP output ended inside JSON body"
        messages.append(json.loads(stream[start:end].decode("utf-8")))
        offset = end
    return messages


def _source_request(root_uri: str, definition_uri: str, usage_uri: str) -> bytes:
    definition = "fn greet(name: String):\n    print(name)\n"
    usage = "fn main():\n    greet(\"Mira\")\n"
    packets = [
        _packet("initialize", {"processId": None, "rootUri": root_uri,
                                "capabilities": {"general": {"positionEncodings": ["utf-16"]}}}, 1),
        _packet("initialized"),
        _packet("textDocument/didOpen", {"textDocument": {
            "uri": definition_uri, "languageId": "whisper", "version": 1, "text": definition,
        }}),
        _packet("textDocument/didOpen", {"textDocument": {
            "uri": usage_uri, "languageId": "whisper", "version": 1, "text": usage,
        }}),
        _packet("textDocument/definition", {
            "textDocument": {"uri": usage_uri}, "position": {"line": 1, "character": 6},
        }, 2),
        _packet("textDocument/references", {
            "textDocument": {"uri": usage_uri}, "position": {"line": 1, "character": 6},
            "context": {"includeDeclaration": True},
        }, 3),
        _packet("workspace/symbol", {"query": "gree"}, 4),
        _packet("textDocument/didChange", {
            "textDocument": {"uri": usage_uri, "version": 2},
            "contentChanges": [{"text": "fn main():\n    print(\"changed\")\n"}],
        }),
        _packet("textDocument/references", {
            "textDocument": {"uri": definition_uri}, "position": {"line": 0, "character": 5},
            "context": {"includeDeclaration": True},
        }, 5),
        _packet("textDocument/didClose", {"textDocument": {"uri": usage_uri}}),
        _packet("workspace/symbol", {"query": "greet"}, 6),
        _packet("shutdown", identifier=7),
        _packet("exit"),
    ]
    return b"".join(_frame(packet) for packet in packets)


@pytest.mark.parametrize("entrypoint", ["module", "script"])
def test_stdio_lsp_end_to_end_navigation_and_document_overlay(entrypoint):
    workspace = ROOT / "tests" / "v10" / "_whisp631_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    definition_file = workspace / "greetings.wh"
    usage_file = workspace / "main.wh"
    definition_file.write_text("fn greet(name: String):\n    print(name)\n", encoding="utf-8")
    usage_file.write_text("fn main():\n    greet(\"Mira\")\n", encoding="utf-8")
    try:
        root_uri = workspace.as_uri()
        definition_uri = definition_file.as_uri()
        usage_uri = usage_file.as_uri()
        command = ([sys.executable, "-m", "whisper_lang.cli.main", "lsp"]
                   if entrypoint == "module" else
                   [sys.executable, str(ROOT / "whisper_lang" / "lsp" / "server.py")])
        run = subprocess.run(
            command,
            input=_source_request(root_uri, definition_uri, usage_uri),
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        assert run.returncode == 0, run.stderr.decode("utf-8", errors="replace")
        messages = _decode(run.stdout)
        by_id = {message["id"]: message for message in messages if "id" in message}
        assert set(by_id) == {1, 2, 3, 4, 5, 6, 7}
        capabilities = by_id[1]["result"]["capabilities"]
        assert capabilities["positionEncoding"] == "utf-16"
        assert capabilities["definitionProvider"] is True
        assert capabilities["referencesProvider"] is True
        assert capabilities["workspaceSymbolProvider"] is True
        definition = by_id[2]["result"]
        assert definition["uri"] == definition_uri
        assert definition["range"]["start"] == {"line": 0, "character": 3}
        assert definition["range"]["end"] == {"line": 0, "character": 8}
        references = by_id[3]["result"]
        assert {(item["uri"], item["range"]["start"]["line"]) for item in references} == {
            (definition_uri, 0), (usage_uri, 1),
        }
        symbols = by_id[4]["result"]
        assert [(item["name"], item["location"]["uri"]) for item in symbols] == [
            ("greet", definition_uri),
        ]
        changed_refs = by_id[5]["result"]
        assert len(changed_refs) == 1 and changed_refs[0]["uri"] == definition_uri
        disk_symbols = by_id[6]["result"]
        assert len(disk_symbols) == 1 and disk_symbols[0]["name"] == "greet"
        assert by_id[7]["result"] is None
        assert not [message for message in messages if "error" in message]
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_631_LSP_V2_E2E_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
