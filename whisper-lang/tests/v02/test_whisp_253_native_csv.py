import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_csv import (
    emit_csv_format_call,
    emit_csv_helper,
    emit_csv_parse_call,
    format_csv_row_py,
    parse_csv_line_py,
)


def test_native_csv_codegen():
    helper = emit_csv_helper()
    assert "pub fn parse_csv_line" in helper
    assert "pub fn format_csv_row" in helper
    assert emit_csv_parse_call("line") == "parse_csv_line(line)"
    assert emit_csv_format_call("row") == "format_csv_row(&row)"

    parsed = parse_csv_line_py('a,"b,c","d""e"')
    assert parsed == ["a", "b,c", 'd"e']
    assert format_csv_row_py(parsed) == 'a,"b,c","d""e"'


if __name__ == "__main__":
    test_native_csv_codegen()
    print("WHISP-253_PASS")
