import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.jsonl_lib import JsonlError, iter_records, read, write, write_records


def test_real_generator_stream_round_trips_many_records_without_precollecting(tmp_path):
    path, produced = tmp_path / "many.jsonl", []

    def records():
        for index in range(1000):
            produced.append(index)
            yield {"index": index, "label": "caf\u00e9", "square": index * index}

    assert write_records(path, records()) == 1000
    assert produced == list(range(1000))
    reader = iter_records(path)
    assert iter(reader) is reader
    for index, record in enumerate(reader):
        assert record == {"index": index, "label": "caf\u00e9", "square": index * index}


def test_reader_reports_physical_line_number_and_closes_on_early_stop(tmp_path, monkeypatch):
    path = tmp_path / "lines.jsonl"
    path.write_bytes(b'{"valid":1}\n\n  \ninvalid JSON\n')
    handles = []
    original = Path.open

    def capture(self, *args, **kwargs):
        handle = original(self, *args, **kwargs)
        if self == path and args and args[0] == "rb":
            handles.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", capture)
    reader = iter_records(path)
    assert next(reader) == {"valid": 1}
    with pytest.raises(JsonlError) as error:
        next(reader)
    assert error.value.code == "INVALID_JSON" and error.value.line_number == 4
    assert handles[-1].closed
    reader = iter_records(path)
    assert next(reader) == {"valid": 1} and not handles[-1].closed
    reader.close()
    assert handles[-1].closed


def test_failed_overwrite_preserves_original_and_cleans_staging_file(tmp_path):
    path = tmp_path / "original.jsonl"
    write_records(path, [{"original": 42}])
    before = path.read_bytes()
    with pytest.raises(JsonlError) as error:
        write_records(path, [{"valid": 1}, {"invalid": object()}])
    assert error.value.line_number == 2 and path.read_bytes() == before
    assert not list(tmp_path.glob("*.part"))
    failure = RuntimeError("producer failure")

    def failing_records():
        yield {"first": 1}
        raise failure

    with pytest.raises(RuntimeError) as error:
        write_records(path, failing_records())
    assert error.value is failure and path.read_bytes() == before


def test_append_separates_unterminated_last_record_and_keeps_prior_complete_records(tmp_path):
    path = tmp_path / "append.jsonl"
    path.write_bytes(b'{"index":0}')
    assert write(path, [{"index": 1}], append=True) == 1
    assert list(read(path)) == [{"index": 0}, {"index": 1}]
    with pytest.raises(JsonlError):
        write(path, [{"index": 2}, {"bad": float("nan")}], append=True)
    assert list(read(path)) == [{"index": 0}, {"index": 1}, {"index": 2}]
    before = path.read_bytes()
    assert write(path, [], append=True) == 0 and path.read_bytes() == before


def test_bounded_reads_and_writes_reject_large_lines_without_replacing_destination(tmp_path):
    path = tmp_path / "limited.jsonl"
    path.write_bytes(b'{"small":1}\n' + b'"' + b"x" * 100 + b'"\n')
    reader = iter_records(path, max_line_bytes=32)
    assert next(reader) == {"small": 1}
    with pytest.raises(JsonlError) as error:
        next(reader)
    assert error.value.code == "LINE_TOO_LARGE" and error.value.line_number == 2
    before = path.read_bytes()
    with pytest.raises(JsonlError):
        write_records(path, ["x" * 100], max_line_bytes=32)
    assert path.read_bytes() == before


def test_primitives_blank_lines_invalid_utf8_and_nonfinite_json(tmp_path):
    path = tmp_path / "values.jsonl"
    assert write(path, [None, True, 42, [1, 2]]) == 4
    assert list(read(path)) == [None, True, 42, [1, 2]]
    for raw in (b"\xff\n", b"NaN\n", b"\n"):
        path.write_bytes(raw)
        with pytest.raises(JsonlError):
            list(iter_records(path, skip_blank=False))


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_456_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
