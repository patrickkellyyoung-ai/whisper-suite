"""WHISP-406: Pandas DataFrame <-> `std.df` conversion bridge.

``df_to_pandas`` turns a Whisper ``std.df.DataFrame`` into a pandas
DataFrame with column order preserved (pandas infers dtypes; ``None``
in a numeric column becomes NaN, as usual). ``pandas_to_df`` goes the
other way into the immutable stdlib frame: numpy scalars are unboxed
to native Python values, NaN/NaT become ``None`` by default, duplicate
or MultiIndex columns are refused with typed errors, and a pandas
index can optionally ride along as a regular first column
(``include_index=True``). Round-tripping is value-exact for the types
std.df holds (str/int/float/bool/None).
"""
from __future__ import annotations

from whisper_lang.stdlib.df_lib import DataFrame


class PandasBridgeError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def _pd():
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - host dependent
        raise PandasBridgeError(
            "PANDAS_MISSING", f"pandas is not available on this host: {exc}") from exc
    return pd


def _native(pd, value, nan_to_none: bool):
    """numpy/pandas scalar -> native Python value, honouring NaN policy."""
    if value is None:
        return None
    # pandas NA / NaT / NaN (scalar-safe check).
    try:
        if pd.isna(value) and not isinstance(value, (list, tuple, dict)):
            return None if nan_to_none else value
    except (TypeError, ValueError):
        pass
    item = getattr(value, "item", None)
    if callable(item):
        try:
            value = item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, bool) or isinstance(value, (int, float, str, bytes)):
        return value
    # Timestamps/dates and everything else: keep a native Python object
    # when possible (Timestamp -> datetime via to_pydatetime).
    to_pydatetime = getattr(value, "to_pydatetime", None)
    if callable(to_pydatetime):
        try:
            return to_pydatetime()
        except Exception:
            pass
    return value


def df_to_pandas(df: DataFrame, *, index=None):
    """std.df DataFrame -> pandas DataFrame (column order preserved)."""
    pd = _pd()
    if not isinstance(df, DataFrame):
        raise PandasBridgeError(
            "BAD_TYPE", f"expected std.df DataFrame, got {type(df).__name__}")
    frame = pd.DataFrame(list(df.rows), columns=list(df.columns))
    if index is not None:
        frame.index = pd.Index(list(index), name="index")
    return frame


def pandas_to_df(frame, *, include_index: bool = False,
                 index_name: str | None = None,
                 nan_to_none: bool = True) -> DataFrame:
    """pandas DataFrame -> std.df DataFrame (immutable, native values)."""
    pd = _pd()
    if not isinstance(frame, pd.DataFrame):
        raise PandasBridgeError(
            "BAD_TYPE", f"expected pandas DataFrame, got {type(frame).__name__}")
    if isinstance(frame.columns, pd.MultiIndex):
        raise PandasBridgeError(
            "MULTIINDEX_COLUMNS",
            "MultiIndex columns cannot map to std.df's flat columns; "
            "flatten them first (e.g. '_'.join(map(str, col)))")
    columns = [str(c) for c in frame.columns]
    if len(set(columns)) != len(columns):
        dupes = sorted({c for c in columns if columns.count(c) > 1})
        raise PandasBridgeError(
            "DUPLICATE_COLUMNS", f"duplicate column names after str(): {dupes}")
    records = frame.to_dict(orient="records")
    rows = [{col: _native(pd, row[orig], nan_to_none)
             for col, orig in zip(columns, frame.columns)}
            for row in records]
    if include_index:
        idx_name = index_name or (frame.index.name and str(frame.index.name)) or "index"
        if idx_name in columns:
            raise PandasBridgeError(
                "INDEX_COLLISION",
                f"index column name {idx_name!r} already exists in the frame")
        idx_values = [_native(pd, v, nan_to_none) for v in frame.index]
        rows = [{idx_name: v, **row} for v, row in zip(idx_values, rows)]
        columns = [idx_name, *columns]
    return DataFrame(columns, rows)


def column_dtypes(frame) -> dict:
    """{column: pandas dtype string} for a pandas DataFrame."""
    pd = _pd()
    if not isinstance(frame, pd.DataFrame):
        raise PandasBridgeError(
            "BAD_TYPE", f"expected pandas DataFrame, got {type(frame).__name__}")
    return {str(c): str(frame[c].dtype) for c in frame.columns}


def series_to_list(series, *, nan_to_none: bool = True) -> list:
    pd = _pd()
    if not isinstance(series, pd.Series):
        raise PandasBridgeError(
            "BAD_TYPE", f"expected pandas Series, got {type(series).__name__}")
    return [_native(pd, v, nan_to_none) for v in series.tolist()]


def list_to_series(values, *, name: str | None = None):
    pd = _pd()
    return pd.Series(list(values), name=name)


__all__ = [
    "PandasBridgeError", "df_to_pandas", "pandas_to_df", "column_dtypes",
    "series_to_list", "list_to_series",
]
