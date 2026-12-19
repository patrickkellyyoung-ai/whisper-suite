"""Actual CSV parsing, atomic writer failures and bounded gigabyte roundtrip."""
import gc
import tracemalloc

import pytest

from whisper_lang.stdlib import csv_stream
from whisper_lang.stdlib.csv_stream import CsvStreamError, read_dicts, read_rows, write_dicts, write_rows


def test_unicode_quoted_delimiters_multiline_and_all_newline_styles(tmp_path):
    path = tmp_path / "quoted.csv"
    rows = [["name", "value"], ["\u03bb", 'comma, quote " and\nnext\rline'], ["plain", "tail"]]
    assert write_rows(path, (row for row in rows)) == 3
    assert list(read_rows(path)) == rows
    path.write_bytes(b"a,b\rc,d\r")
    assert list(read_rows(path)) == [["a", "b"], ["c", "d"]]
    path.write_bytes(b"a;b\n\nc;d\n")
    assert list(read_rows(path, delimiter=";")) == [["a", "b"], ["c", "d"]]
    assert list(read_rows(path, delimiter=";", skip_blank=False))[1] == []


def test_dict_headers_exact_width_and_numeric_writer(tmp_path):
    path = tmp_path / "dicts.csv"
    assert write_dicts(path, [{"name": "a", "value": 3}, {"value": True, "name": "b"}],
                       ["name", "value"]) == 2
    assert list(read_dicts(path)) == [{"name": "a", "value": "3"}, {"name": "b", "value": "True"}]
    for raw, code, line_number in (
        (b"a,a\n1,2\n", "INVALID_HEADER", 1),
        (b"a,b\n1\n", "WIDTH_MISMATCH", 2),
        (b"a,b\n1,2,3\n", "WIDTH_MISMATCH", 2),
        (b"", "INVALID_HEADER", 1),
    ):
        path.write_bytes(raw)
        with pytest.raises(CsvStreamError) as caught:
            list(read_dicts(path))
        assert (caught.value.code, caught.value.line_number) == (code, line_number)


def test_limits_cover_physical_multiline_logical_and_columns(tmp_path):
    path = tmp_path / "limits.csv"
    path.write_bytes(b"x" * 30 + b"\n")
    with pytest.raises(CsvStreamError) as caught:
        list(read_rows(path, max_line_bytes=20))
    assert caught.value.code == "LINE_TOO_LARGE"
    path.write_bytes(b'"' + b"x\n" * 20 + b'"\n')
    with pytest.raises(CsvStreamError) as caught:
        list(read_rows(path, max_line_bytes=10, max_record_bytes=20))
    assert caught.value.code == "RECORD_TOO_LARGE"
    path.write_bytes(b"a,b,c\n")
    with pytest.raises(CsvStreamError) as caught:
        list(read_rows(path, max_columns=2))
    assert caught.value.code == "TOO_MANY_COLUMNS"
    path.write_bytes(b"good\n\xff\n")
    with pytest.raises(CsvStreamError) as caught:
        list(read_rows(path))
    assert caught.value.code == "INVALID_UTF8" and caught.value.line_number == 2
    path.write_bytes(b'a,"unterminated\n')
    with pytest.raises(CsvStreamError) as caught:
        list(read_rows(path))
    assert caught.value.code == "PARSE_ERROR"


def test_failed_overwrite_producer_and_dict_width_preserve_old_target(tmp_path):
    path = tmp_path / "preserve.csv"
    write_rows(path, [["old", "data"]])
    before = path.read_bytes()

    def broken():
        yield ["first"]
        raise RuntimeError("producer failed")

    with pytest.raises(RuntimeError, match="producer failed"):
        write_rows(path, broken())
    for bad_row in ([None], [float("nan")], ["x" * 80], "not-a-row", []):
        with pytest.raises(CsvStreamError):
            write_rows(path, [["first"], bad_row], max_record_bytes=60)
        assert path.read_bytes() == before
    with pytest.raises(CsvStreamError):
        write_dicts(path, [{"a": 1, "extra": 2}], ["a"])
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.part")) == []


def test_early_generator_close_releases_real_file_handle(tmp_path):
    path = tmp_path / "close.csv"
    write_rows(path, [["a"], ["b"]])
    iterator = read_rows(path)
    assert next(iterator) == ["a"]
    root = iterator.gi_frame.f_locals["records"]
    handle = root.gi_frame.f_locals["handle"]
    assert not handle.closed
    iterator.close()
    assert handle.closed
    assert list(read_rows(path)) == [["a"], ["b"]]


def test_actual_gibibyte_roundtrip_has_bounded_python_allocation(tmp_path):
    path = tmp_path / "gibibyte.csv"
    payload = "x" * 65500
    count = 16400
    gc.collect()
    tracemalloc.start()
    try:
        assert write_rows(path, ([number, payload] for number in range(count))) == count
        size = path.stat().st_size
        assert size >= 1024 ** 3
        read_count = 0
        for read_count, row in enumerate(read_rows(path), 1):
            assert row == [str(read_count - 1), payload]
        _, peak = tracemalloc.get_traced_memory()
        assert read_count == count and peak < 8 * 1024 * 1024
        print(f"CSV_GIB_ROUNDTRIP_OK bytes={size} rows={read_count} python_peak_bytes={peak}")
    finally:
        tracemalloc.stop()
        if path.exists():
            path.unlink()


def test_real_whisper_vm_streams_reader_directly_into_writer(tmp_path):
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source_path, target_path = tmp_path / "input.csv", tmp_path / "output.csv"
    write_rows(source_path, [["a", "b"], ["1", "quoted, value"]])
    source = '''
fn main(stream, source, target):
    return stream.write_rows(target, stream.read_rows(source))
'''
    interpreter = WhisperInterpreter(parse_program(source))
    assert interpreter.call("main", [csv_stream, str(source_path), str(target_path)]) == 2
    assert list(read_rows(target_path)) == [["a", "b"], ["1", "quoted, value"]]


def main() -> int:
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("WHISP_455_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
