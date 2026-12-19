"""Real SQLite, Whisper import and HTTP acceptance for the table browser."""

import json
from pathlib import Path
import sqlite3
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.vm.full_runtime import run_whisper_program
from whisper_lang.web import sqlite_viewer
from whisper_lang.web.serve_engine import WhisperWebApp
from whisper_lang.web.sqlite_widget import read_page


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "sales & data.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute('CREATE TABLE "sales "" <&" (id INTEGER PRIMARY KEY, name TEXT, amount REAL)')
        connection.executemany('INSERT INTO "sales "" <&" VALUES (?, ?, ?)', [
            (1, '<script>alert("x")</script>', 12.5),
            (2, "North & West", 20),
            (3, None, 30),
        ])
        connection.execute("CREATE TABLE empty (value TEXT)")
    return path


def test_real_bounded_pages_and_no_mutation(database):
    before = database.read_bytes()
    page = read_page(database, 'sales " <&', limit=2)
    assert page.tables == ("empty", 'sales " <&')
    assert page.columns == ("id", "name", "amount")
    assert [row["id"] for row in page.rows] == [1, 2]
    assert page.total == 3
    assert page.has_next and not page.has_previous
    last = read_page(database, page.table_name, limit=2, offset=2)
    assert last.rows == ({"id": 3, "name": None, "amount": 30.0},)
    assert last.has_previous and not last.has_next
    assert database.read_bytes() == before


def test_html_escaping_selector_and_links(database):
    markup = sqlite_viewer(database, 'sales " <&', limit=2, widget_id='db"><script>')
    assert '<script>' not in markup
    assert '&lt;script&gt;alert' in markup
    assert 'North &amp; West' in markup
    assert 'value="sales &quot; &lt;&amp;" selected' in markup
    assert 'Rows 1-2 of 3' in markup
    assert 'table=sales+%22+%3C%26&amp;limit=2&amp;offset=2' in markup
    assert 'aria-disabled="true">Previous' in markup


def test_empty_tables_and_empty_database(database, tmp_path):
    empty = read_page(database, "empty")
    assert empty.columns == ("value",) and empty.rows == () and empty.total == 0
    assert "Rows 0-0 of 0" in sqlite_viewer(database, "empty")
    path = tmp_path / "empty.sqlite"
    sqlite3.connect(path).close()
    assert "No user tables." in sqlite_viewer(path)


@pytest.mark.parametrize("kwargs", [
    {"limit": 0}, {"limit": 1001}, {"limit": True},
    {"offset": -1}, {"offset": False},
    {"table_name": "sales; DROP TABLE empty;--"}, {"table_name": "bad\0name"},
])
def test_invalid_inputs_are_explicit(database, kwargs):
    with pytest.raises(ValueError):
        read_page(database, **kwargs)
    assert "empty" in read_page(database).tables


def test_missing_and_invalid_database_do_not_become_empty_success(tmp_path):
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        sqlite_viewer(missing)
    assert not missing.exists()
    invalid = tmp_path / "invalid.sqlite"
    invalid.write_text("not SQLite")
    with pytest.raises(sqlite3.DatabaseError):
        sqlite_viewer(invalid)


def test_whisper_import_and_actual_http(database):
    source = (
        "import std.web as web\n"
        "fn main():\n"
        f"    return web.sqlite_viewer({json.dumps(str(database))}, 'sales \" <&', limit=2)\n"
    )
    rendered, _, _ = run_whisper_program(source, capture_stdout=True)
    app = WhisperWebApp()

    @app.route("/")
    def index(_state, _request):
        return 200, "text/html; charset=utf-8", rendered

    address = app.start_background()
    try:
        with urlopen(address, timeout=5) as response:
            markup = response.read().decode("utf-8")
            assert response.status == 200
            assert 'data-wh-widget="sqlite-viewer"' in markup
            assert "Rows 1-2 of 3" in markup
            assert "12.5" in markup
    finally:
        app.stop()
