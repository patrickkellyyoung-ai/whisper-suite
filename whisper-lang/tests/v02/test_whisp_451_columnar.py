"""WHISP-451 acceptance: std.parquet_lite columnar serialization.

Run: python tests/v02/test_whisp_451_columnar.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.columnar_lib import (  # noqa: E402
    ColumnarError, from_rows, read_table, to_rows, write_table,
)


def roundtrip(columns):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.wcol"
        write_table(path, columns)
        return read_table(path), path.read_bytes()


def test_mixed_types_roundtrip():
    cols = {
        "id": [1, 2, 3],
        "score": [1.5, None, 2.25],
        "name": ["ada", "bo", "cy"],
        "ok": [True, False, None],
        "note": [None, None, None],
    }
    out, _ = roundtrip(cols)
    assert out == cols, out
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in out["id"])
    assert isinstance(out["score"][0], float)


def test_unicode_and_empty_strings():
    cols = {"s": ["héllo→", "", "日本語", None]}
    out, _ = roundtrip(cols)
    assert out == cols


def test_empty_table_and_zero_rows():
    out, _ = roundtrip({"a": [], "b": []})
    assert out == {"a": [], "b": []}
    out2, _ = roundtrip({})
    assert out2 == {}


def test_int_float_promotion_and_mixed_to_string():
    out, _ = roundtrip({"x": [1, 2.5, 3]})
    assert out["x"] == [1.0, 2.5, 3.0] and all(isinstance(v, float) for v in out["x"])
    out2, _ = roundtrip({"x": [1, "two", True]})
    assert out2["x"] == ["1", "two", "True"]


def test_dictionary_and_compression_actually_shrink():
    values = ["repeated-value"] * 1000
    _, raw = roundtrip({"s": values})
    naive = len(json.dumps(values).encode("utf-8"))
    assert len(raw) < naive / 4, (len(raw), naive)
    ints = list(range(1000))
    _, raw2 = roundtrip({"n": ints})
    assert len(raw2) < 9000  # zlib on sequential int64s beats 8B/value


def test_crc_detects_corruption():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.wcol"
        write_table(path, {"a": [1, 2, 3]})
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        try:
            read_table(path)
        except ColumnarError as e:
            assert "CRC" in str(e)
        else:
            raise AssertionError("expected CRC ColumnarError")


def test_bad_magic_and_truncation():
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "bad.bin"
        p1.write_bytes(b"NOTAWCOL file contents here......")
        p2 = Path(td) / "cut.wcol"
        write_table(p2, {"a": [1, 2, 3], "b": ["x", "y", "z"]})
        blob = p2.read_bytes()
        p2.write_bytes(blob[:len(blob) // 2])
        for p in (p1, p2):
            try:
                read_table(p)
            except ColumnarError:
                pass
            else:
                raise AssertionError(f"expected ColumnarError for {p.name}")
        try:
            read_table(Path(td) / "missing.wcol")
        except ColumnarError:
            pass
        else:
            raise AssertionError("expected ColumnarError for missing file")


def test_ragged_and_bad_columns_rejected():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.wcol"
        for fn in (
            lambda: write_table(path, {"a": [1, 2], "b": [1]}),
            lambda: write_table(path, {"": [1]}),
            lambda: write_table(path, [1, 2, 3]),
        ):
            try:
                fn()
            except ColumnarError:
                pass
            else:
                raise AssertionError("expected ColumnarError")


def test_rows_helpers_roundtrip():
    rows = [{"id": 1, "name": "ada"}, {"id": 2}, {"id": 3, "name": None, "extra": 9}]
    cols = from_rows(rows)
    assert cols == {"id": [1, 2, 3], "name": ["ada", None, None], "extra": [None, None, 9]}
    back = to_rows(cols)
    assert back[0] == {"id": 1, "name": "ada", "extra": None}
    assert back[1] == {"id": 2, "name": None, "extra": None}
    explicit = from_rows(rows[:1], columns=["id"])
    assert explicit == {"id": [1]}
    try:
        to_rows({"a": [1], "b": [1, 2]})
    except ColumnarError:
        pass
    else:
        raise AssertionError("expected ColumnarError for ragged to_rows")


def test_rows_survive_binary_roundtrip():
    rows = [{"id": i, "v": i * 0.5, "s": f"s{i % 3}"} for i in range(50)]
    cols = from_rows(rows)
    out, _ = roundtrip(cols)
    assert to_rows(out) == rows


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-451 PASS: parquet_lite ({len(tests)} tests) - columnar WCOL1 round-trip + CRC")
    print("WHISP451_COLUMNAR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
