"""WHISP-406 acceptance: std.df <-> pandas round-trips and policies."""
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.pandas_bridge import (  # noqa: E402
    PandasBridgeError, column_dtypes, df_to_pandas, list_to_series,
    pandas_to_df, series_to_list,
)
from whisper_lang.stdlib.df_lib import DataFrame  # noqa: E402


def test_df_to_pandas_columns_and_values():
    df = DataFrame(["name", "age", "score"], [
        {"name": "Ada", "age": 36, "score": 9.5},
        {"name": "Bo", "age": 2, "score": None},
    ])
    frame = df_to_pandas(df)
    assert list(frame.columns) == ["name", "age", "score"]
    assert frame.shape == (2, 3)
    assert frame.loc[0, "name"] == "Ada"
    assert pd.isna(frame.loc[1, "score"])  # None became NaN in a float column
    dtypes = column_dtypes(frame)
    assert dtypes["score"] == "float64"


def test_pandas_to_df_native_values_and_nan_policy():
    frame = pd.DataFrame({
        "i": pd.array([1, 2], dtype="Int64"),
        "f": [1.5, float("nan")],
        "s": ["a", "b"],
        "when": pd.to_datetime(["2026-01-01", None]),
    })
    df = pandas_to_df(frame)
    assert df.columns == ("i", "f", "s", "when")
    assert df.rows[0]["i"] == 1 and type(df.rows[0]["i"]) is int  # unboxed
    assert df.rows[1]["f"] is None  # NaN -> None by default
    assert df.rows[1]["when"] is None  # NaT -> None
    assert df.rows[0]["when"] is not None
    raw = pandas_to_df(frame, nan_to_none=False)
    assert raw.rows[1]["f"] != raw.rows[1]["f"]  # NaN preserved when asked


def test_round_trip_is_value_exact():
    df = DataFrame(["name", "n", "x"], [
        {"name": "a", "n": 1, "x": 2.5},
        {"name": "b", "n": 2, "x": 3.5},
    ])
    back = pandas_to_df(df_to_pandas(df))
    assert back.to_dicts() == df.to_dicts()
    with_none = DataFrame(["v"], [{"v": 1.0}, {"v": None}, {"v": 3.0}])
    assert pandas_to_df(df_to_pandas(with_none)).to_dicts() == with_none.to_dicts()


def test_include_index_round_trip():
    frame = pd.DataFrame({"v": [10, 20]}, index=pd.Index([7, 8], name="rowid"))
    df = pandas_to_df(frame, include_index=True)
    assert df.columns == ("rowid", "v")
    assert df.to_dicts() == [{"rowid": 7, "v": 10}, {"rowid": 8, "v": 20}]
    plain = pandas_to_df(frame)
    assert plain.columns == ("v",)
    clash = pd.DataFrame({"index": [1]}, index=[5])
    with pytest.raises(PandasBridgeError, match="INDEX_COLLISION"):
        pandas_to_df(clash, include_index=True)


def test_empty_frames():
    empty = DataFrame(["a", "b"], [])
    frame = df_to_pandas(empty)
    assert frame.shape == (0, 2) and list(frame.columns) == ["a", "b"]
    back = pandas_to_df(frame)
    assert back.columns == ("a", "b") and back.to_dicts() == []


def test_bad_inputs_typed():
    with pytest.raises(PandasBridgeError, match="BAD_TYPE"):
        df_to_pandas("not a df")  # type: ignore[arg-type]
    with pytest.raises(PandasBridgeError, match="BAD_TYPE"):
        pandas_to_df({"a": [1]})  # type: ignore[arg-type]
    dup = pd.DataFrame([[1, 2]], columns=["x", "x"])
    with pytest.raises(PandasBridgeError, match="DUPLICATE_COLUMNS"):
        pandas_to_df(dup)
    multi = pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([("g", "x")]))
    with pytest.raises(PandasBridgeError, match="MULTIINDEX_COLUMNS"):
        pandas_to_df(multi)


def test_series_bridge():
    s = list_to_series([1, None, 3], name="vals")
    out = series_to_list(s)
    assert out[0] == 1 and out[1] is None and out[2] == 3
    with pytest.raises(PandasBridgeError):
        series_to_list([1, 2])  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: std.df <-> pandas round-trips value-exact; NaN/index/dup policies enforced")
        print("WHISP-406 PASS: Pandas DataFrame <-> `std.df` conversion bridge")
    raise SystemExit(rc)
