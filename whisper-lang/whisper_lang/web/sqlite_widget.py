"""Read-only SQLite table browser with bounded pages and escaped HTML."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import html
from pathlib import Path
import sqlite3
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.df_lib import DataFrame
from whisper_lang.web.table_widget import table


@dataclass(frozen=True)
class SQLitePage:
    tables: tuple[str, ...]
    table_name: str | None
    columns: tuple[str, ...]
    rows: tuple[dict, ...]
    total: int
    limit: int
    offset: int

    @property
    def has_previous(self) -> bool:
        return self.offset > 0

    @property
    def has_next(self) -> bool:
        return self.offset + len(self.rows) < self.total


def read_page(database: str | Path, table_name: str | None = None, *,
              limit: int = 50, offset: int = 0) -> SQLitePage:
    """Read one transactionally consistent page; never create or write a DB."""
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer from 1 to 1000")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if table_name is not None and (not isinstance(table_name, str) or "\0" in table_name):
        raise ValueError("table_name must be a string without NUL characters")
    path = Path(database).resolve(strict=True)
    if not path.is_file():
        raise ValueError("database must be an existing file")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        names = tuple(row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT GLOB 'sqlite_*' ORDER BY name"
        ))
        if table_name is None:
            table_name = names[0] if names else None
        if table_name is None:
            return SQLitePage(names, None, (), (), 0, limit, offset)
        if table_name not in names:
            raise ValueError(f"unknown SQLite table: {table_name!r}")
        identifier = '"' + table_name.replace('"', '""') + '"'
        total = connection.execute(f"SELECT COUNT(*) FROM {identifier}").fetchone()[0]
        cursor = connection.execute(
            f"SELECT * FROM {identifier} LIMIT ? OFFSET ?", (limit, offset)
        )
        columns = tuple(item[0] for item in cursor.description)
        rows = tuple(dict(zip(columns, record)) for record in cursor.fetchall())
        return SQLitePage(names, table_name, columns, rows, total, limit, offset)


def sqlite_viewer(database: str | Path, table_name: str | None = None, *,
                  limit: int = 50, offset: int = 0, widget_id: str = "sqlite") -> str:
    """Render a table selector, current page and GET pagination controls.

    The hosting route should pass its ``table``, ``limit`` and ``offset`` query
    parameters to this renderer. It returns HTML, not a database-writing API.
    """
    page = read_page(database, table_name, limit=limit, offset=offset)
    esc_id = html.escape(widget_id, quote=True)
    if page.table_name is None:
        return f'<section id="{esc_id}" data-wh-widget="sqlite-viewer"><p>No user tables.</p></section>'
    options = "".join(
        f'<option value="{html.escape(name, quote=True)}"'
        f'{" selected" if name == page.table_name else ""}>{html.escape(name)}</option>'
        for name in page.tables
    )
    selector = (
        f'<form method="get"><label>Table <select name="table">{options}</select></label>'
        f'<input type="hidden" name="limit" value="{limit}">'
        '<button type="submit">Browse</button></form>'
    )
    frame = DataFrame(page.columns, list(page.rows))
    body = table(frame, widget_id=widget_id + "-rows")
    controls = []
    for label, enabled, target in (
        ("Previous", page.has_previous, max(0, offset - limit)),
        ("Next", page.has_next, offset + limit),
    ):
        if enabled:
            query = html.escape(urlencode({
                "table": page.table_name, "limit": limit, "offset": target
            }), quote=True)
            controls.append(f'<a href="?{query}">{label}</a>')
        else:
            controls.append(f'<span aria-disabled="true">{label}</span>')
    first = offset + 1 if page.rows else 0
    last = offset + len(page.rows) if page.rows else 0
    return (
        f'<section id="{esc_id}" data-wh-widget="sqlite-viewer">{selector}{body}'
        f'<p>Rows {first}-{last} of {page.total}</p>'
        f'<nav aria-label="SQLite pages">{" ".join(controls)}</nav></section>'
    )


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v04" / "test_whisp_499_sqlite_widget.py"), "-q"])
    if result == 0:
        print("WHISP499_SQLITE_WIDGET_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
