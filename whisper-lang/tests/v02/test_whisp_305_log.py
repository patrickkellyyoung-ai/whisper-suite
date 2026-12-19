"""WHISP-305 acceptance: log levels and JSONL file output."""
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.log_lib import (  # noqa: E402
    ConsoleSink, JsonlSink, Logger, get_logger,
)

FIXED = datetime(2026, 12, 12, 18, 0, 0, tzinfo=timezone.utc)


def _logger(sinks, level="DEBUG", **kw):
    return Logger("svc", level=level, sinks=sinks, clock=lambda: FIXED, **kw)


def test_levels_filter_and_console_format():
    stream = io.StringIO()
    log = _logger([ConsoleSink(stream)], level="INFO")
    assert log.debug("hidden") is None
    log.info("started", port=8080, mode="fast")
    log.warn("slow", ms=1200)
    log.error("failed", code=42)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 3
    assert "INFO" in lines[0] and "started" in lines[0] and "port=8080" in lines[0]
    assert "WARN" in lines[1] and "ms=1200" in lines[1]
    assert "ERROR" in lines[2] and "code=42" in lines[2]
    assert lines[0].startswith("2026-12-12T18:00:00")
    log.set_level("ERROR")
    log.info("now hidden")
    assert len(stream.getvalue().splitlines()) == 3
    assert not log.is_enabled_for("WARN") and log.is_enabled_for("ERROR")


def test_jsonl_sink_records_and_fields(tmp_path):
    path = tmp_path / "app.jsonl"
    log = _logger([JsonlSink(path)], context={"service": "api", "region": "eu"})
    log.info("started", port=8080)
    child = log.child(request_id="r-1")
    child.debug("payload", bytes=512)
    child.error("boom", level="not-a-level-name")  # reserved key namespaced
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["level"] for r in records] == ["INFO", "DEBUG", "ERROR"]
    assert records[0]["msg"] == "started" and records[0]["port"] == 8080
    assert records[0]["service"] == "api" and records[0]["logger"] == "svc"
    assert records[0]["ts"] == "2026-12-12T18:00:00+00:00"
    assert records[1]["request_id"] == "r-1" and records[1]["bytes"] == 512
    assert records[2]["level"] == "ERROR" and records[2]["f_level"] == "not-a-level-name"


def test_jsonl_rotation(tmp_path):
    path = tmp_path / "rot.jsonl"
    sink = JsonlSink(path, max_bytes=220, backups=2)
    log = _logger([sink])
    for i in range(12):
        log.info(f"message-{i:02d}", seq=i)
    assert path.exists()
    rotated = tmp_path / "rot.jsonl.1"
    assert rotated.exists()
    assert not (tmp_path / "rot.jsonl.3").exists()  # backups capped at 2
    all_lines = []
    for cand in (tmp_path / "rot.jsonl.2", rotated, path):
        if cand.exists():
            all_lines += cand.read_text().splitlines()
    seqs = [json.loads(line)["seq"] for line in all_lines]
    assert seqs == sorted(seqs) and seqs[-1] == 11 and len(seqs) >= 6
    assert path.stat().st_size <= 220 + 200  # bounded by rotation


def test_exception_and_module_convenience():
    log = _logger([ConsoleSink(io.StringIO())])
    try:
        raise RuntimeError("disk full")
    except RuntimeError as exc:
        rec = log.exception("write failed", exc, path="/tmp/x")
    assert rec["level"] == "ERROR" and rec["error"] == "disk full"
    assert rec["error_type"] == "RuntimeError" and rec["path"] == "/tmp/x"
    with pytest.raises(ValueError, match="unknown log level"):
        get_logger("x", level="SHOUTY")


def test_warning_alias_and_int_levels():
    stream = io.StringIO()
    log = _logger([ConsoleSink(stream)], level=30)
    log.warn("careful")
    assert log.info("hidden") is None
    assert "WARN" in stream.getvalue()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: levels filter, console lines formatted, JSONL records + rotation verified")
        print("WHISP-305 PASS: std.log structured console & JSONL file logger")
    raise SystemExit(rc)
