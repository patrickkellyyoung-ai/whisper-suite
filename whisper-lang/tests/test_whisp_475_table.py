"""WHISP-475: web.table filters and sorts a frame."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.df_lib import DataFrame  # noqa: E402
from whisper_lang.web.table_widget import TableError, table  # noqa: E402

TOKEN = "WHISP_475_OK"


def test_search_and_sort_render_real_rows() -> None:
    frame = DataFrame(
        ["name", "score"],
        [
            {"name": "Ada", "score": 10},
            {"name": "Bea", "score": 30},
            {"name": "Cam", "score": 20},
        ],
    )
    html = table(frame, query="", sort_by="score", descending=True)
    assert 'data-wh-widget="table"' in html
    assert html.index(">Bea<") < html.index(">Cam<") < html.index(">Ada<")
    filtered = table(frame, query="ada")
    assert ">Ada<" in filtered and ">Bea<" not in filtered and ">Cam<" not in filtered
    assert 'data-sort="score"' in html and 'data-dir="desc"' in html
    assert "&lt;script&gt;" in table(DataFrame(["name"], [{"name": "<script>"}]), query="")


def test_unknown_sort_column_is_rejected() -> None:
    frame = DataFrame(["name"], [{"name": "Ada"}])
    try:
        table(frame, sort_by="missing")
    except TableError as exc:
        assert "missing" in str(exc)
        return
    raise AssertionError("unknown column was accepted")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL table")
        return int(rc) or 1
    print("PASS table=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
