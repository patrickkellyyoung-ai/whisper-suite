"""Live data table for `web.table(df)` with search and column sort."""
from __future__ import annotations

import html
from typing import Any, Mapping, Sequence


class TableError(ValueError):
    pass


def _columns_and_rows(df: Any) -> tuple[tuple[str, ...], tuple[Mapping[str, Any], ...]]:
    if hasattr(df, "columns") and hasattr(df, "rows"):
        columns = tuple(str(name) for name in df.columns)
        rows = tuple(df.rows)
    elif isinstance(df, Sequence) and df and isinstance(df[0], Mapping):
        columns = tuple(str(name) for name in df[0].keys())
        rows = tuple(df)
    else:
        raise TableError("table() needs a frame with columns and rows, or a list of row mappings")
    if not columns:
        raise TableError("table() needs at least one column")
    return columns, rows


def _cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def filter_rows(df: Any, query: str = "") -> list[dict[str, Any]]:
    columns, rows = _columns_and_rows(df)
    needle = query.strip().lower()
    kept = []
    for row in rows:
        record = {name: row.get(name) for name in columns}
        if not needle or any(needle in _cell(record[name]).lower() for name in columns):
            kept.append(record)
    return kept


def sort_rows(rows: Sequence[Mapping[str, Any]], column: str, *, descending: bool = False) -> list[dict[str, Any]]:
    if rows and column not in rows[0]:
        raise TableError(f"unknown sort column {column!r}")
    copied = [dict(row) for row in rows]

    def key(row: Mapping[str, Any]):
        value = row.get(column)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (0, float(value), "")
        return (1, 0.0, _cell(value).lower())

    return sorted(copied, key=key, reverse=descending)


def table(df: Any, *, query: str = "", sort_by: str | None = None, descending: bool = False, widget_id: str = "table") -> str:
    columns, _rows = _columns_and_rows(df)
    visible = filter_rows(df, query)
    if sort_by:
        if sort_by not in columns:
            raise TableError(f"unknown sort column {sort_by!r}")
        visible = sort_rows(visible, sort_by, descending=descending)
    esc_id = html.escape(widget_id, quote=True)
    esc_query = html.escape(query, quote=True)
    head = "".join(
        f'<th data-col="{html.escape(name, quote=True)}">{html.escape(name)}</th>'
        for name in columns
    )
    body_rows = []
    for record in visible:
        cells = "".join(f"<td>{html.escape(_cell(record[name]))}</td>" for name in columns)
        body_rows.append(f"<tr>{cells}</tr>")
    body = "".join(body_rows)
    sort_attr = html.escape(sort_by or "", quote=True)
    direction = "desc" if descending else "asc"
    return (
        f'<div id="{esc_id}" data-wh-widget="table" data-sort="{sort_attr}" data-dir="{direction}">'
        f'<input type="search" value="{esc_query}" data-wh-table-search="{esc_id}" />'
        f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )
