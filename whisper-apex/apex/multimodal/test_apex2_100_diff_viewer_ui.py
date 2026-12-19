"""Check real editor previews and file writes against stale and invalid drafts."""
import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from apex.server.app import ApexStudioServer, ApexStudioState, UI_ROOT
from diff_viewer_ui import DraftConflict, review_draft, save_reviewed_draft


def test_preview_is_read_only_until_accept(tmp_path):
    file = tmp_path / "config.py"
    original, draft = "color = 'blue'\n", "color = '<red>'\n"
    file.write_text(original, encoding="utf-8")
    review = review_draft(file.name, original, draft)
    assert review["changed"] and "-color = 'blue'" in review["diff"]
    assert "+color = '<red>'" in review["diff"]
    assert file.read_text(encoding="utf-8") == original
    save_reviewed_draft(file, original, draft)
    assert file.read_text(encoding="utf-8") == draft


def test_stale_review_refuses_to_overwrite_an_external_edit(tmp_path):
    file = tmp_path / "config.py"
    file.write_text("external edit\n", encoding="utf-8")
    with pytest.raises(DraftConflict, match="changed on disk"):
        save_reviewed_draft(file, "loaded text\n", "editor draft\n")
    assert file.read_text(encoding="utf-8") == "external edit\n"


def test_sensitive_file_warning_and_invalid_preview():
    assert review_draft(".env", "MODE=dev\n", "MODE=demo\n")["warnings"]
    with pytest.raises(ValueError, match="size limit"):
        review_draft("notes", "", "x" * 100_001)


def test_studio_routes_preview_and_accept_real_file(tmp_path):
    file = tmp_path / "draft.txt"
    file.write_text("before\n", encoding="utf-8")
    state = ApexStudioState(tmp_path / "state.db")
    body = json.dumps({
        "root": str(tmp_path), "path": file.name,
        "expected": "before\n", "content": "after\n",
    })
    with ApexStudioServer(("127.0.0.1", 0), state, UI_ROOT) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)

        def post(path):
            connection.request("POST", path, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())

        try:
            status, preview = post("/api/workspace/diff")
            assert status == 200 and "+after" in preview["diff"]
            assert file.read_text(encoding="utf-8") == "before\n"
            assert post("/api/workspace/file")[0] == 200
            assert file.read_text(encoding="utf-8") == "after\n"
            assert post("/api/workspace/file")[0] == 409
        finally:
            connection.close()
            server.shutdown()
            worker.join()
