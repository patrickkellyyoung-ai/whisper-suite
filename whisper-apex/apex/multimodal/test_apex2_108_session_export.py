"""Decode actual session archives and verify integrity and failure behavior."""
import hashlib
import json
from zipfile import ZipFile

import pytest

from apex.contracts import ChatMessage
from session_export import export_session


def test_zip_roundtrip_preserves_entries_and_content(tmp_path):
    dest = tmp_path / "session.zip"
    messages = [ChatMessage("user", "R\u00e9sum\u00e9"), ChatMessage("tool", "done", tool_call_id="call-1")]
    diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n+new\n"
    receipt = {"passed": True, "run_id": "real-123"}
    export_session(dest, "../arbitrary-session-id", messages, [diff], [receipt])
    with ZipFile(dest) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["session_id"] == "../arbitrary-session-id"
        assert set(bundle.namelist()) == {
            "manifest.json", "transcript.json", "diffs/0001.patch", "receipts/0001.json"
        }
        assert {name: hashlib.sha256(bundle.read(name)).hexdigest()
                for name in bundle.namelist() if name != "manifest.json"} == manifest["files"]
        rows = json.loads(bundle.read("transcript.json"))
        assert rows[0]["content"] == messages[0].content and rows[1]["tool_call_id"] == "call-1"
        assert bundle.read("diffs/0001.patch").decode() == diff
        assert json.loads(bundle.read("receipts/0001.json")) == receipt


def test_failed_export_preserves_existing_bundle(tmp_path, monkeypatch):
    import session_export

    dest = export_session(tmp_path / "session.zip", "original", [], [], [])
    original = dest.read_bytes()

    def fail_replace(source, destination):
        raise PermissionError("destination is locked")

    monkeypatch.setattr(session_export.os, "replace", fail_replace)
    with pytest.raises(PermissionError, match="destination is locked"):
        export_session(dest, "replacement", [], [], [])
    assert dest.read_bytes() == original
    assert list(tmp_path.iterdir()) == [dest]
