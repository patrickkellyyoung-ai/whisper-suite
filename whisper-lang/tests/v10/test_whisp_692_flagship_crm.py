"""Actual Whisper source, persistent SQLite, REST CRUD and live Edge dashboard."""

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "flagship_crm.wh"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from playwright.sync_api import sync_playwright

from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture
def crm(tmp_path):
    _, _, env = run_whisper_program(DEMO.read_text(encoding="utf-8"), source_path=DEMO,
                                   call_main=False, capture_stdout=True)
    database = tmp_path / "crm.sqlite"
    app = env["build_app"](str(database))
    address = app.start_background()
    try:
        yield address, database
    finally:
        app.stop()


def api(address, method="GET", path="/api/customers", body=None):
    payload = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(address + path, data=payload, method=method,
                      headers={"Content-Type": "application/json"})
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.loads(response.read().decode("utf-8"))


def test_real_rest_crud_and_sqlite_persistence(crm):
    address, database = crm
    assert api(address) == (200, [])
    created = {"name": "First <script>", "company": "O'Reilly"}
    status, customer = api(address, "POST", body=created)
    assert status == 201
    assert customer == {"id": 1, **created}
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT name, company FROM customers").fetchall() == [
            ("First <script>", "O'Reilly")
        ]
    with urlopen(address, timeout=5) as response:
        markup = response.read().decode("utf-8")
    assert "First &lt;script&gt;" in markup and "First <script>" not in markup
    updated = {"name": "Updated", "company": "Company"}
    assert api(address, "PUT", "/api/customers/1", updated) == (200, {"id": 1, **updated})
    assert api(address, path="/api/customers/1") == (200, {"id": 1, **updated})
    assert api(address, "DELETE", "/api/customers/1") == (200, {"deleted": 1})
    assert api(address, path="/api/customers/1")[0] == 404
    assert api(address) == (200, [])


@pytest.mark.parametrize("body", [
    [], {"name": "   "}, {"name": "x" * 121}, {"name": "Valid", "company": None},
    {"name": "Valid", "id": 99},
])
def test_invalid_customer_input_does_not_write(crm, body):
    address, _ = crm
    assert api(address, "POST", body=body)[0] == 422
    assert api(address) == (200, [])


def test_invalid_api_and_dashboard_parameters_are_explicit(crm):
    address, _ = crm
    assert api(address, path="/api/customers?limit=abc")[0] == 400
    assert api(address, path="/api/customers?limit=1001")[0] == 400
    assert api(address, path="/api/customers/nope")[0] == 400
    for query in ("?limit=0", "?offset=-1", "?table=sqlite_master"):
        with pytest.raises(HTTPError) as error:
            urlopen(address + "/" + query, timeout=5)
        assert error.value.code == 400
        error.value.close()


def test_real_edge_form_and_pagination(crm):
    address, database = crm
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page()
            page.goto(address)
            page.locator('#customer-form input[name="name"]').fill("Browser Customer")
            page.locator('#customer-form input[name="company"]').fill("Browser Company")
            page.get_by_role("button", name="Add customer").click()
            page.locator("table").get_by_text("Browser Customer", exact=True).wait_for(timeout=5000)
            assert api(address) == (200, [{"id": 1, "name": "Browser Customer", "company": "Browser Company"}])
            for name in ("Second", "Third"):
                assert api(address, "POST", body={"name": name})[0] == 201
            page.goto(address + "/?table=customers&limit=1&offset=1")
            assert page.get_by_text("Rows 2-2 of 3", exact=True).is_visible()
            assert page.locator("table").get_by_text("Second", exact=True).is_visible()
            page.get_by_role("link", name="Next", exact=True).click()
            assert page.get_by_text("Rows 3-3 of 3", exact=True).is_visible()
            assert page.locator("table").get_by_text("Third", exact=True).is_visible()
        finally:
            browser.close()
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 3


def test_actual_standalone_cli_readiness_and_cleanup(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    child = subprocess.Popen(
        [sys.executable, "-u", "-m", "whisper_lang.cli.main", "run", str(DEMO),
         "--", str(tmp_path / "standalone.sqlite"), "0"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        line = child.stdout.readline().strip()
        assert line.startswith("WHISP692_CRM_READY "), line
        address = line.split(" ", 1)[1]
        assert api(address) == (200, [])
        with urlopen(address, timeout=5) as response:
            assert response.status == 200
            assert "Local CRM" in response.read().decode("utf-8")
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
        child.stdout.close()
        child.stderr.close()
    assert child.returncode is not None
    assert (tmp_path / "standalone.sqlite").is_file()


def test_database_failure_is_logged_and_returns_unavailable(crm, caplog):
    address, database = crm
    database.rename(database.with_suffix(".saved.sqlite"))
    database.mkdir()
    assert api(address, "POST", body={"name": "Not saved"}) == (
        503, {"error": "database_unavailable"}
    )
    assert "CRM database open failed" in caplog.text
    with pytest.raises(HTTPError) as error:
        urlopen(address, timeout=5)
    assert error.value.code == 503
    error.value.close()


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result == 0:
        print("WHISP692_FLAGSHIP_CRM_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
