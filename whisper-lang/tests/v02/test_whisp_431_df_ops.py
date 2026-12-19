"""WHISP-431 acceptance: std.df group_by/aggregate/sort/join/pivot.

Run: python tests/v02/test_whisp_431_df_ops.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.df_lib import DataFrame, DataFrameError, from_rows  # noqa: E402
from whisper_lang.stdlib.df_ops import (  # noqa: E402
    aggregate, group_by, join, pivot, sort_values,
)

SALES = [
    {"region": "EU", "month": "2026-01", "amount": 100, "units": 2, "rep": "ada"},
    {"region": "US", "month": "2026-01", "amount": 200, "units": 4, "rep": "bo"},
    {"region": "EU", "month": "2026-02", "amount": 300, "units": 6, "rep": "ada"},
    {"region": "EU", "month": "2026-02", "amount": None, "units": 1, "rep": "cy"},
    {"region": "US", "month": "2026-02", "amount": 50, "units": 1, "rep": "bo"},
]


def sales():
    return from_rows(SALES)


def test_group_by_aggregate_all_kinds():
    out = group_by(sales(), "region").aggregate({
        "total": ("amount", "sum"),
        "n": "count",
        "amounts_seen": ("amount", "count"),
        "avg_units": ("units", "mean"),
        "lo": ("amount", "min"),
        "hi": ("amount", "max"),
        "first_rep": ("rep", "first"),
        "last_rep": ("rep", "last"),
        "reps": ("rep", "nunique"),
    })
    assert out.columns == ("region", "total", "n", "amounts_seen", "avg_units",
                           "lo", "hi", "first_rep", "last_rep", "reps")
    rows = {r["region"]: r for r in out.rows}
    assert list(rows) == ["EU", "US"]  # first-seen group order
    eu = rows["EU"]
    assert eu["total"] == 400 and eu["n"] == 3 and eu["amounts_seen"] == 2
    assert eu["avg_units"] == 3.0 and eu["lo"] == 100 and eu["hi"] == 300
    assert eu["first_rep"] == "ada" and eu["last_rep"] == "cy" and eu["reps"] == 2
    assert rows["US"]["total"] == 250


def test_group_by_callable_and_multi_key_and_count():
    out = group_by(sales(), "region", "month").agg({
        "spread": ("amount", lambda vs: max(v for v in vs if v is not None)
                   - min(v for v in vs if v is not None)),
    })
    assert out.columns == ("region", "month", "spread")
    assert len(out) == 4
    feb_eu = [r for r in out.rows if r["region"] == "EU" and r["month"] == "2026-02"][0]
    assert feb_eu["spread"] == 0  # only one non-null amount (300)
    counts = group_by(sales(), "rep").count()
    assert {r["rep"]: r["count"] for r in counts.rows} == {"ada": 2, "bo": 2, "cy": 1}


def test_whole_frame_aggregate():
    out = aggregate(sales(), {"total": ("amount", "sum"), "n": "count",
                              "mean_units": ("units", "mean")})
    assert out.shape == (1, 3)
    row = out.rows[0]
    assert row == {"total": 650, "n": 5, "mean_units": 2.8}, row
    empty = aggregate(from_rows([], columns=["amount"]), {"total": ("amount", "sum"), "n": "count"})
    assert empty.rows[0] == {"total": None, "n": 0}


def test_sort_multikey_none_last_stable():
    df = sales()
    out = sort_values(df, by=["region", "amount"], ascending=[True, False])
    assert [(r["region"], r["amount"]) for r in out.rows] == [
        ("EU", 300), ("EU", 100), ("EU", None), ("US", 200), ("US", 50)]
    asc = sort_values(df, by="amount")
    assert [r["amount"] for r in asc.rows] == [50, 100, 200, 300, None]
    desc = sort_values(df, by="amount", ascending=False)
    assert [r["amount"] for r in desc.rows] == [300, 200, 100, 50, None]  # None still last
    # stability: equal region keeps original order
    by_region = sort_values(df, by="region")
    assert [r["rep"] for r in by_region.rows if r["region"] == "EU"] == ["ada", "ada", "cy"]


def test_join_inner_left_outer():
    users = from_rows([
        {"id": 1, "name": "ada", "team": "x"},
        {"id": 2, "name": "bo", "team": "y"},
        {"id": 3, "name": "cy", "team": "z"},
    ])
    orders = from_rows([
        {"id": 1, "item": "pen"},
        {"id": 1, "item": "pad"},
        {"id": 4, "item": "mug"},
    ])
    inner = join(users, orders, on="id")
    assert [(r["name"], r["item"]) for r in inner.rows] == [("ada", "pen"), ("ada", "pad")]
    left = join(users, orders, on="id", how="left")
    assert [r["item"] for r in left.rows] == ["pen", "pad", None, None]
    assert [r["name"] for r in left.rows[:2]] == ["ada", "ada"]
    outer = join(users, orders, on="id", how="outer")
    assert len(outer) == 5
    mug = [r for r in outer.rows if r["item"] == "mug"][0]
    assert mug["id"] == 4 and mug["name"] is None  # right key preserved
    right = join(users, orders, on="id", how="right")
    assert [r["item"] for r in right.rows] == ["pen", "pad", "mug"]


def test_join_suffixes_and_composite_and_renamed_keys():
    a = from_rows([{"k1": 1, "k2": "e", "v": 10}])
    b = from_rows([{"k1": 1, "k2": "e", "v": 20}])
    out = join(a, b, on=["k1", "k2"])
    assert out.columns == ("k1", "k2", "v_x", "v_y")
    assert out.rows[0] == {"k1": 1, "k2": "e", "v_x": 10, "v_y": 20}
    renamed = join(a, from_rows([{"rk1": 1, "rk2": "e", "w": 5}]),
                   left_on=["k1", "k2"], right_on=["rk1", "rk2"])
    assert renamed.columns == ("k1", "k2", "v", "w") and renamed.rows[0]["w"] == 5


def test_pivot_sum_and_mean_with_fill():
    out = pivot(sales(), index="region", columns="month", values="amount", agg="sum", fill=0)
    assert out.columns == ("region", "2026-01", "2026-02")
    rows = {r["region"]: r for r in out.rows}
    assert rows["EU"] == {"region": "EU", "2026-01": 100, "2026-02": 300}
    assert rows["US"] == {"region": "US", "2026-01": 200, "2026-02": 50}
    mean_out = pivot(sales(), index="month", columns="region", values="units", agg="mean")
    feb = {r["month"]: r for r in mean_out.rows}["2026-02"]
    assert feb["EU"] == 3.5 and feb["US"] == 1.0
    # missing combination -> fill (None default)
    sparse = pivot(sales(), index="rep", columns="region", values="amount", agg="sum")
    ada = {r["rep"]: r for r in sparse.rows}["ada"]
    assert ada["US"] is None and ada["EU"] == 400


def test_ops_return_new_frames_original_untouched():
    df = sales()
    _ = sort_values(df, by="amount")
    _ = group_by(df, "region").aggregate({"n": "count"})
    assert df.rows[0]["amount"] == 100 and len(df) == 5


def test_errors_are_loud():
    df = sales()
    for fn in (
        lambda: group_by(df),
        lambda: group_by(df, "nope"),
        lambda: group_by(df, "region").aggregate({"x": ("nope", "sum")}),
        lambda: group_by(df, "region").aggregate({"x": ("amount", "median")}),
        lambda: group_by(df, "region").aggregate({"x": "sum"}),
        lambda: aggregate(df, {}),
        lambda: sort_values(df, by="nope"),
        lambda: sort_values(df, by=["region", "amount"], ascending=[True]),
        lambda: join(df, df, on="region", how="sideways"),
        lambda: join(df, df),
        lambda: join(df, df, on="nope"),
        lambda: pivot(df, index="region", columns="month", values="nope"),
        lambda: pivot(df, index="region", columns="month", values="amount", agg="median"),
    ):
        try:
            fn()
        except DataFrameError:
            pass
        else:
            raise AssertionError("expected DataFrameError")


def test_join_collision_still_errors():
    a = from_rows([{"id": 1, "v": 1}])
    b = from_rows([{"id": 1, "v": 2, "v_x": 3}])
    try:
        join(a, b, on="id")
    except DataFrameError:
        pass
    else:
        raise AssertionError("expected collision DataFrameError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-431 PASS: std.df ops ({len(tests)} tests) - group_by/aggregate/sort/join/pivot")
    print("WHISP431_DF_OPS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
