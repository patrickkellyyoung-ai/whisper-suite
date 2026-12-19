"""WHISP-431: std.df operations - group_by, aggregate, sort, join & pivot.

Advanced relational operations over the WHISP-430
:class:`~whisper_lang.stdlib.df_lib.DataFrame` (immutable in, new frame
out, errors raise ``DataFrameError``):

>>> grouped = group_by(df, "region")
>>> grouped.aggregate({"revenue": ("amount", "sum"), "n": "count"})
>>> join(left, right, on="user_id", how="left")
>>> pivot(df, index="month", columns="region", values="amount", agg="sum")
>>> sort_values(df, by=["region", "amount"], ascending=[True, False])

Aggregate kinds: ``sum``, ``count`` (rows, or non-null values when a
column is given), ``mean``, ``min``, ``max``, ``first``, ``last``,
``nunique``, or any callable ``list -> value``.  ``None`` values are
skipped by sum/mean/min/max; an all-None group aggregates to ``None``.
Sorts are stable, multi-key, and always place ``None`` last.
Joins support composite keys and inner/left/right/outer modes with
``_x``/``_y`` suffixes for overlapping non-key columns.
"""
from __future__ import annotations

from functools import cmp_to_key
from typing import Any, Callable, Iterable, Union

from whisper_lang.stdlib.df_lib import DataFrame, DataFrameError

__all__ = [
    "group_by", "GroupedFrame", "aggregate", "sort_values", "sort",
    "join", "pivot", "AGGS",
]

AGGS = ("sum", "count", "mean", "min", "max", "first", "last", "nunique")


# --------------------------------------------------------------------------
# aggregation core
# --------------------------------------------------------------------------
def _agg_scalar(values: list, agg) -> Any:
    """Aggregate one column's values (may contain None) with one agg kind."""
    if callable(agg):
        return agg(list(values))
    if agg == "count":
        return sum(1 for v in values if v is not None)
    present = [v for v in values if v is not None]
    if agg == "first":
        return values[0] if values else None
    if agg == "last":
        return values[-1] if values else None
    if agg == "nunique":
        return len(set(present))
    if not present:
        return None
    if agg == "sum":
        return sum(present)
    if agg == "mean":
        return sum(present) / len(present)
    if agg == "min":
        return min(present)
    if agg == "max":
        return max(present)
    raise DataFrameError(f"unknown aggregate {agg!r}; expected one of {AGGS} or a callable")


def _parse_spec(spec: dict, df: DataFrame, context="aggregate"):
    """Normalize {out_name: (col, agg) | agg} into [(out, col|None, agg)]."""
    if not isinstance(spec, dict) or not spec:
        raise DataFrameError(f"{context} requires a non-empty mapping of output -> (column, agg)")
    parsed = []
    for out_name, rule in spec.items():
        if isinstance(rule, (tuple, list)):
            if len(rule) != 2:
                raise DataFrameError(f"{context} rule for {out_name!r} must be (column, agg)")
            col, agg = rule
        else:
            col, agg = None, rule
        if col is not None:
            df._require_columns([col])
        elif agg != "count" and not callable(agg):
            raise DataFrameError(
                f"{context} rule {out_name!r}: a bare {agg!r} needs no column only for 'count'; "
                "use (column, agg)")
        if out_name in df.columns and col is not None and out_name == col:
            # overwriting the source column in output is allowed only via group keys
            pass
        parsed.append((str(out_name), col, agg))
    return parsed


def _run_agg(rows: list, parsed: list) -> dict:
    out = {}
    for out_name, col, agg in parsed:
        if agg == "count" and col is None:
            out[out_name] = len(rows)
        else:
            out[out_name] = _agg_scalar([r[col] for r in rows], agg)
    return out


# --------------------------------------------------------------------------
# group_by / aggregate
# --------------------------------------------------------------------------
class GroupedFrame:
    """Rows partitioned by key columns, in first-seen group order."""

    def __init__(self, df: DataFrame, keys: tuple):
        df._require_columns(keys)
        self._df = df
        self._keys = tuple(keys)
        self._groups: dict = {}
        self._order: list = []
        for row in df.rows:
            key = tuple(row[k] for k in self._keys)
            if key not in self._groups:
                self._groups[key] = []
                self._order.append(key)
            self._groups[key].append(row)

    @property
    def keys(self) -> tuple:
        return self._keys

    def __len__(self) -> int:
        return len(self._order)

    def aggregate(self, spec: dict) -> DataFrame:
        """Aggregate each group: keys + one output column per spec entry."""
        parsed = _parse_spec(spec, self._df, "group_by.aggregate")
        out_cols = list(self._keys) + [name for name, _, _ in parsed]
        if len(set(out_cols)) != len(out_cols):
            raise DataFrameError(f"aggregate output columns collide: {out_cols}")
        rows = []
        for key in self._order:
            row = dict(zip(self._keys, key))
            row.update(_run_agg(self._groups[key], parsed))
            rows.append(row)
        return DataFrame(out_cols, rows)

    agg = aggregate

    def count(self) -> DataFrame:
        return self.aggregate({"count": "count"})


def group_by(df: DataFrame, *keys: str) -> GroupedFrame:
    if len(keys) == 1 and isinstance(keys[0], (list, tuple)):
        keys = tuple(keys[0])
    if not keys:
        raise DataFrameError("group_by requires at least one key column")
    return GroupedFrame(df, tuple(keys))


def aggregate(df: DataFrame, spec: dict) -> DataFrame:
    """Whole-frame aggregation: exactly one output row (even when empty)."""
    parsed = _parse_spec(spec, df, "aggregate")
    out_cols = [name for name, _, _ in parsed]
    return DataFrame(out_cols, [_run_agg(list(df.rows), parsed)])


# --------------------------------------------------------------------------
# sort
# --------------------------------------------------------------------------
def sort_values(df: DataFrame, by: Union[str, Iterable[str]],
                ascending: Union[bool, Iterable[bool]] = True) -> DataFrame:
    """Stable multi-key sort. ``None`` always sorts last, either direction."""
    cols = [by] if isinstance(by, str) else list(by)
    if not cols:
        raise DataFrameError("sort_values requires at least one column")
    df._require_columns(cols)
    if isinstance(ascending, bool):
        dirs = [ascending] * len(cols)
    else:
        dirs = list(ascending)
        if len(dirs) != len(cols):
            raise DataFrameError("ascending must be a bool or match len(by)")
    rows = list(df.rows)

    def compare(a, b):
        for col, asc in zip(cols, dirs):
            va, vb = a[col], b[col]
            if va is None and vb is None:
                continue
            if va is None:
                return 1          # None last regardless of direction
            if vb is None:
                return -1
            if va == vb:
                continue
            less = va < vb if asc else va > vb
            return -1 if less else 1
        return 0

    try:
        rows.sort(key=cmp_to_key(compare))
    except TypeError as exc:
        raise DataFrameError(f"cannot sort mixed-type column: {exc}") from exc
    return DataFrame(df.columns, rows)


sort = sort_values


# --------------------------------------------------------------------------
# join
# --------------------------------------------------------------------------
def _key_tuple(row: dict, cols: list) -> tuple:
    return tuple(row[c] for c in cols)


def join(left: DataFrame, right: DataFrame, on=None, left_on=None, right_on=None,
         how: str = "inner", suffixes=("_x", "_y")) -> DataFrame:
    """Relational join: inner / left / right / outer on one or more keys.

    ``on`` names shared key column(s); ``left_on``/``right_on`` allow
    differently-named keys (the left key name is kept). Overlapping
    non-key columns get ``suffixes``. Unmatched sides fill ``None``.
    """
    if how not in ("inner", "left", "right", "outer"):
        raise DataFrameError(f"how must be inner/left/right/outer, got {how!r}")
    if on is not None and (left_on is not None or right_on is not None):
        raise DataFrameError("pass either on= or left_on=/right_on=, not both")
    if on is not None:
        lkeys = [on] if isinstance(on, str) else list(on)
        rkeys = list(lkeys)
    elif left_on is not None and right_on is not None:
        lkeys = [left_on] if isinstance(left_on, str) else list(left_on)
        rkeys = [right_on] if isinstance(right_on, str) else list(right_on)
        if len(lkeys) != len(rkeys):
            raise DataFrameError("left_on and right_on must have the same length")
    else:
        raise DataFrameError("join requires on= or left_on=/right_on=")
    if not lkeys:
        raise DataFrameError("join requires at least one key column")
    left._require_columns(lkeys)
    right._require_columns(rkeys)

    lsx, rsx = suffixes
    overlap = (set(left.columns) - set(lkeys)) & (set(right.columns) - set(rkeys))
    lname = {c: (c + lsx if c in overlap else c) for c in left.columns}
    rname = {c: (c + rsx if c in overlap else c) for c in right.columns
             if c not in rkeys}
    out_cols = [lname[c] for c in left.columns] + [rname[c] for c in right.columns
                                                   if c not in rkeys]
    if len(set(out_cols)) != len(out_cols):
        raise DataFrameError(f"join output columns collide even with suffixes {suffixes}: {out_cols}")

    def merged(lrow, rrow):
        row = {}
        for c in left.columns:
            row[lname[c]] = None if lrow is None else lrow[c]
        for c in right.columns:
            if c in rkeys:
                continue
            row[rname[c]] = None if rrow is None else rrow[c]
        if lrow is None and rrow is not None:
            for lk, rk in zip(lkeys, rkeys):
                row[lname[lk]] = rrow[rk]
        return row

    rindex: dict = {}
    for rrow in right.rows:
        rindex.setdefault(_key_tuple(rrow, rkeys), []).append(rrow)

    out = []
    matched_right = set()
    for lrow in left.rows:
        matches = rindex.get(_key_tuple(lrow, lkeys), [])
        if matches:
            for rrow in matches:
                matched_right.add(id(rrow))
                out.append(merged(lrow, rrow))
        elif how in ("left", "outer"):
            out.append(merged(lrow, None))
    if how in ("right", "outer"):
        for rrow in right.rows:
            if id(rrow) not in matched_right:
                out.append(merged(None, rrow))
    return DataFrame(out_cols, out)


# --------------------------------------------------------------------------
# pivot
# --------------------------------------------------------------------------
def pivot(df: DataFrame, index: str, columns: str, values: str,
          agg: Union[str, Callable] = "mean", fill=None) -> DataFrame:
    """Wide table: rows = distinct ``index``, columns = distinct
    ``columns`` values (first-seen order), cells aggregate ``values``.
    Missing combinations get ``fill``."""
    df._require_columns([index, columns, values])
    if not isinstance(agg, str) and not callable(agg):
        raise DataFrameError("agg must be an aggregate name or a callable")
    if isinstance(agg, str) and agg not in AGGS:
        raise DataFrameError(f"unknown pivot aggregate {agg!r}; expected one of {AGGS} or a callable")

    idx_order: list = []
    col_order: list = []
    cells: dict = {}
    for row in df.rows:
        iv, cv = row[index], row[columns]
        if iv not in idx_order:
            idx_order.append(iv)
        label = str(cv)
        if cv not in col_order:
            col_order.append(cv)
        cells.setdefault((iv, cv), []).append(row[values])

    out_cols = [index] + [str(c) for c in col_order]
    if len(set(out_cols)) != len(out_cols):
        raise DataFrameError(f"pivot output columns collide: {out_cols}")
    rows = []
    for iv in idx_order:
        row = {index: iv}
        for cv in col_order:
            vals = cells.get((iv, cv))
            row[str(cv)] = fill if vals is None else _agg_scalar(vals, agg)
        rows.append(row)
    return DataFrame(out_cols, rows)
