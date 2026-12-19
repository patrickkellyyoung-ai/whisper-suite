"""WHISP-432: safe terminal, HTML, CSV and JSON DataFrame exports."""

from __future__ import annotations

import csv
import io
import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.df_export import (
    DataFrameExportError, render_html, render_terminal, to_csv, to_json,
    write_csv, write_json,
)
from whisper_lang.stdlib.df_lib import DataFrame, from_rows, read_csv
from whisper_lang.vm.full_runtime import run_whisper_program

PASS_TOKEN = "WHISP-432 PASS"


@pytest.fixture
def output_prefix() -> Path:
    prefix = Path(__file__).parent / f".whisp-432-{uuid.uuid4().hex}"
    yield prefix
    for target in prefix.parent.glob(prefix.name + "-*"):
        target.unlink(missing_ok=True)


def test_terminal_table_handles_empty_unicode_width_and_untrusted_controls() -> None:
    frame = DataFrame(["name", "note"], [
        {"name": "東京", "note": "ready\x1b[31m\nnow"},
        {"name": "Ada", "note": "a long description"},
    ])
    complete = render_terminal(frame)
    assert "\x1b" not in complete and "ready[31m now" in complete
    rendered = render_terminal(frame, title="People", max_width=8)
    assert "People" in rendered and "東京" in rendered
    assert "…" in rendered
    ascii_table = render_terminal(frame, style="ascii")
    assert ascii_table.startswith("+") and "| name" in ascii_table
    assert render_terminal(DataFrame([], [])) == "(empty dataframe)"
    with pytest.raises(DataFrameExportError, match="max_width"):
        render_terminal(frame, max_width=0)
    with pytest.raises(DataFrameExportError, match="style"):
        render_terminal(frame, style="console")


def test_html_csv_and_json_are_escaped_and_round_trip(output_prefix: Path) -> None:
    frame = from_rows([
        {"name": "<Ada & Co>", "active": True, "meta": {"team": "R&D"}},
        {"name": "Lin", "active": False, "meta": None},
    ])
    html_table = render_html(frame, table_class="report compact")
    assert '<table class="report compact">' in html_table
    assert "&lt;Ada &amp; Co&gt;" in html_table and "R&amp;D" in html_table
    assert "<script>" not in html_table
    with pytest.raises(DataFrameExportError, match="table_class"):
        render_html(frame, table_class='x" onclick="bad')

    csv_text = to_csv(frame)
    parsed = list(csv.reader(io.StringIO(csv_text, newline="")))
    assert parsed[0] == ["name", "active", "meta"]
    assert parsed[1] == ["<Ada & Co>", "true", '{"team":"R&D"}']
    assert read_csv(csv_text).shape == (2, 3)
    decoded = json.loads(to_json(frame))
    assert decoded[0] == {"name": "<Ada & Co>", "active": True, "meta": {"team": "R&D"}}

    csv_path = output_prefix.with_name(output_prefix.name + "-table.csv")
    json_path = output_prefix.with_name(output_prefix.name + "-table.json")
    assert write_csv(frame, csv_path) == csv_path.resolve()
    assert write_json(frame, json_path) == json_path.resolve()
    assert json.loads(json_path.read_text(encoding="utf-8")) == decoded
    assert list(csv.reader(io.StringIO(csv_path.read_text(encoding="utf-8")))) == parsed


def test_invalid_values_fail_before_file_replacement_and_whisper_import(output_prefix: Path) -> None:
    bad = from_rows([{"value": float("inf")}])
    with pytest.raises(DataFrameExportError, match="non-finite"):
        to_json(bad)
    target = output_prefix.with_name(output_prefix.name + "-preserve.json")
    target.write_text("existing", encoding="utf-8")
    with pytest.raises(DataFrameExportError, match="non-finite"):
        write_json(bad, target)
    assert target.read_text(encoding="utf-8") == "existing"

    source = '''import std.df_export as export
import std.df_lib as frames
frame = frames.from_rows([{"name": "Ada"}])
print(export.to_json(frame))
'''
    _, _, env = run_whisper_program(source, call_main=False, capture_stdout=True)
    assert env["export"].to_json(env["frame"]) == '[{"name":"Ada"}]'


def main() -> None:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result != 0:
        raise SystemExit(int(result))
    print(PASS_TOKEN)


if __name__ == "__main__":
    main()
