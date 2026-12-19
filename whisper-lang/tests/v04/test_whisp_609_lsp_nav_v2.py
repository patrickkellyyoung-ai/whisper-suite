"""WHISP-609 LSP v2 definition, references, and workspace symbol tests."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.lsp_nav_v2 import NavigationIndex, uri_to_path
from whisper_lang.lsp.server import LanguageServer


def test_definition_and_references_span_multiple_open_documents():
    index = NavigationIndex()
    first = "fn compute(value: Int):\n    let total = value + 1\n    return total\n"
    second = "fn main():\n    let answer = compute(4)\n    print(answer)\n"
    a_uri, b_uri = "file:///workspace/math.wh", "file:///workspace/main.wh"
    index.update_document(a_uri, first)
    index.update_document(b_uri, second)
    definition = index.definition(b_uri, {"line": 1, "character": 19})
    assert definition == {
        "uri": a_uri,
        "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 10}},
    }
    references = index.references(b_uri, {"line": 1, "character": 19})
    assert {(item["uri"], item["range"]["start"]["line"]) for item in references} == {
        (a_uri, 0), (b_uri, 1)
    }
    without_declaration = index.references(b_uri, {"line": 1, "character": 19}, include_declaration=False)
    assert len(without_declaration) == 1 and without_declaration[0]["uri"] == b_uri


def test_tokenization_excludes_comments_and_strings_and_matches_full_identifiers():
    uri = "file:///workspace/source.wh"
    index = NavigationIndex()
    index.update_document(uri, 'fn tool():\n    print("tool toolbox")\n    # tool\n    toolbox = 1\n')
    symbols = index.workspace_symbols("tool")
    assert [item["name"] for item in symbols] == ["tool", "toolbox"]
    refs = index.references(uri, {"line": 0, "character": 4})
    assert len(refs) == 1
    assert index.definition(uri, {"line": 1, "character": 9}) is None


def test_utf16_positions_are_used_for_non_bmp_characters():
    uri = "file:///workspace/unicode.wh"
    index = NavigationIndex()
    source = 'let note = "😀"\nfn target():\n    return 1\n'
    index.update_document(uri, source)
    location = index.definition(uri, {"line": 1, "character": 4})
    assert location["range"]["start"]["character"] == 3
    refs = index.references(uri, {"line": 1, "character": 4})
    assert refs[0]["range"]["end"]["character"] == 9


def test_workspace_symbol_search_includes_disk_files_and_open_overlays():
    workspace = ROOT / "tests" / "v04" / "_whisp609_workspace"
    nested = workspace / "src"
    nested.mkdir(parents=True, exist_ok=True)
    disk_file = nested / "disk_module.wh"
    disk_file.write_text("struct DiskEntry:\n    id: Int\n", encoding="utf-8")
    try:
        index = NavigationIndex([workspace])
        index.update_document((nested / "open.wh").as_uri(), "fn OpenWidget():\n    return 1\n")
        found = index.workspace_symbols("widget")
        assert len(found) == 1 and found[0]["name"] == "OpenWidget"
        disk = index.workspace_symbols("diskentry")
        assert len(disk) == 1 and disk[0]["name"] == "DiskEntry"
        assert uri_to_path(disk[0]["location"]["uri"]) == disk_file
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def test_document_changes_invalidate_index_and_close_removes_overlay():
    uri = "file:///workspace/changed.wh"
    index = NavigationIndex()
    index.update_document(uri, "fn old_name():\n    return 1\n")
    assert [s["name"] for s in index.workspace_symbols("old")] == ["old_name"]
    index.update_document(uri, "fn new_name():\n    return 2\n")
    assert index.workspace_symbols("old") == []
    assert [s["name"] for s in index.workspace_symbols("new")] == ["new_name"]
    index.remove_document(uri)
    assert index.workspace_symbols("new") == []


def test_language_server_advertises_and_serves_navigation_requests():
    server = LanguageServer()
    initialized = server.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
    })[0]["result"]["capabilities"]
    assert initialized["definitionProvider"] is True
    assert initialized["referencesProvider"] is True
    assert initialized["workspaceSymbolProvider"] is True
    uri = "file:///workspace/service.wh"
    server.handle_message({
        "jsonrpc": "2.0", "method": "textDocument/didOpen",
        "params": {"textDocument": {"uri": uri, "languageId": "whisper", "version": 1,
                                      "text": "fn serve():\n    serve()\n"}},
    })
    definition = server.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "textDocument/definition",
        "params": {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 5}},
    })[0]["result"]
    assert definition["uri"] == uri and definition["range"]["start"]["line"] == 0
    references = server.handle_message({
        "jsonrpc": "2.0", "id": 3, "method": "textDocument/references",
        "params": {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 5},
                    "context": {"includeDeclaration": False}},
    })[0]["result"]
    assert len(references) == 1 and references[0]["range"]["start"]["line"] == 1
    symbols = server.handle_message({
        "jsonrpc": "2.0", "id": 4, "method": "workspace/symbol", "params": {"query": "serv"},
    })[0]["result"]
    assert [item["name"] for item in symbols] == ["serve"]


def test_language_server_rejects_invalid_navigation_params():
    server = LanguageServer()
    server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    bad = server.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "workspace/symbol", "params": {"query": 3},
    })[0]
    assert bad["error"]["code"] == -32602


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_609_LSP_NAV_TESTS_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
