"""WHISP-430 DataFrame readers, transformations, validation and exports."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.df_lib import DataFrame, DataFrameError, from_rows, read_csv, read_json
from whisper_lang.vm.full_runtime import run_whisper_program


def test_csv_reader_handles_quotes_multiline_and_filter_select_pipeline():
    frame = read_csv('name,team,score,note\n"Ada, L.",blue,9,"first line\nsecond line"\nLin,red,6,ok\n')
    assert frame.shape == (2, 4)
    assert frame.rows[0]["name"] == "Ada, L."
    assert frame.rows[0]["note"] == "first line\nsecond line"
    result = frame.filter(lambda row: int(row["score"]) >= 7).select("name", "score")
    assert result.columns == ("name", "score")
    assert result.to_dicts() == [{"name": "Ada, L.", "score": "9"}]
    assert read_csv(result.to_csv()).to_dicts() == result.to_dicts()


def test_json_reader_preserves_types_and_filter_by_equality():
    frame = read_json('{"data":[{"id":1,"active":true,"name":"Zoë"},{"id":2,"active":false,"name":"Max"}]}')
    chosen = frame.filter(active=True).select(["name", "id"])
    assert chosen.to_dicts() == [{"name": "Zoë", "id": 1}]
    assert read_json(chosen.to_json()).to_dicts() == chosen.to_dicts()
    assert read_json("[]").shape == (0, 0)


def test_constructors_and_readers_reject_malformed_tabular_shapes():
    with pytest.raises(DataFrameError, match="unique"):
        DataFrame(["x", "x"], [])
    with pytest.raises(DataFrameError, match="unknown"):
        from_rows([{"a": 1, "extra": 2}], ["a"])
    with pytest.raises(DataFrameError, match="unknown column"):
        DataFrame(["a"], [{"a": 1}]).select("missing")
    with pytest.raises(DataFrameError, match="more fields"):
        read_csv("a,b\n1,2,3\n")
    with pytest.raises(DataFrameError, match="same keys"):
        read_json('[{"a":1},{"b":2}]')
    with pytest.raises(DataFrameError, match="non-standard JSON"):
        read_json('[{"x":NaN}]')


def test_frames_copy_input_and_empty_csv_keeps_schema():
    source = [{"x": 1}]
    frame = from_rows(source)
    source[0]["x"] = 99
    assert frame.rows[0]["x"] == 1
    empty = read_csv("x,y\n")
    assert empty.shape == (0, 2)
    assert empty.to_csv() == "x,y\n"


def test_whisper_std_df_import_runs_end_to_end():
    source = '''import df
fn main():
    let frame = df.read_csv("name,score\\nAda,9\\nLin,6\\n")
    let chosen = frame.filter(score="9").select("name")
    print(chosen.to_json())
'''
    _ret, printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert printed == ['[{"name":"Ada"}]']


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP430_DATAFRAME_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
