"""APEX2-113-R2: real Studio browser review and session export roundtrip."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from threading import Thread
from zipfile import ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from playwright.sync_api import expect, sync_playwright

from apex.contracts import ChatMessage
from apex.multimodal.session_export import export_session
from apex.server.app import ApexStudioServer, ApexStudioState, UI_ROOT


def _browser() -> Path | None:
    override = os.environ.get("APEX_TEST_CHROMIUM")
    if override:
        return Path(override)
    if sys.platform == "win32":
        for key in ("ProgramFiles", "ProgramFiles(x86)"):
            directory = os.environ.get(key)
            if directory:
                edge = Path(directory) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
                if edge.is_file():
                    return edge
    for binary in ("chromium", "chromium-browser", "google-chrome"):
        if executable := shutil.which(binary):
            return Path(executable)
    return None


def test_review_and_export_studio_session(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    file = workspace / "notes.txt"
    original, edited = "Before\n", "After <script>literal text</script>\n"
    file.write_text(original, encoding="utf-8")
    state = ApexStudioState(tmp_path / "state.db")
    with ApexStudioServer(("127.0.0.1", 0), state, UI_ROOT) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    executable_path=_browser(), args=["--disable-background-networking"],
                )
                try:
                    page = browser.new_page()
                    page.set_default_timeout(5000)
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    page.locator('[data-pane="workspace"]').click()
                    page.locator("#ws-root").fill(str(workspace))
                    page.locator("#btn-ws-load").click()
                    page.locator("#ws-files").get_by_text(file.name).click()
                    editor = page.locator("#ed-content")
                    expect(editor).to_have_value(original)
                    editor.fill(edited)
                    page.get_by_role("button", name="Preview Changes").click()
                    diff = page.locator("#ed-diff")
                    expect(diff).to_contain_text("+" + edited.rstrip())
                    expect(diff.locator("script")).to_have_count(0)
                    page.get_by_role("button", name="Revert Draft").click()
                    expect(editor).to_have_value(original)
                    assert file.read_text(encoding="utf-8") == original
                    editor.fill(edited)
                    page.get_by_role("button", name="Preview Changes").click()
                    expect(diff).to_contain_text("-Before")
                    reviewed = diff.text_content()
                    with page.expect_response(
                        lambda response: response.url.endswith("/api/workspace/file")
                        and response.request.method == "POST"
                    ) as save:
                        page.get_by_role("button", name="Accept & Save").click()
                    assert save.value.ok
                    accepted = save.value.json()
                    assert file.read_text(encoding="utf-8") == edited
                finally:
                    browser.close()
        finally:
            server.shutdown()
            worker.join()

    dest = export_session(
        tmp_path / "review.zip", "studio-review",
        [ChatMessage("assistant", "Reviewed notes.txt")], [reviewed], [accepted],
    )
    with ZipFile(dest) as bundle:
        patch = bundle.read("diffs/0001.patch")
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["files"]["diffs/0001.patch"] == hashlib.sha256(patch).hexdigest()
        assert patch.decode() == reviewed
        assert json.loads(bundle.read("receipts/0001.json")) == accepted
        assert json.loads(bundle.read("transcript.json"))[0]["content"] == "Reviewed notes.txt"


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-113-R2 SESSION ROUNDTRIP PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
