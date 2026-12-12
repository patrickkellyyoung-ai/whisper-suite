"""Structured JSONL + console runtime logger for Whisper ATLAS."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, TextIO, Union


LEVELS: Dict[str, int] = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
}


def _normalize_level(level: Union[str, int]) -> tuple[str, int]:
    if isinstance(level, int):
        for name, val in LEVELS.items():
            if val == level:
                return name, val
        return f"LEVEL_{level}", level
    upper = str(level).upper()
    if upper not in LEVELS:
        raise ValueError(f"Unknown log level: {level!r}")
    return upper, LEVELS[upper]


class JsonlRuntimeLogger:
    """Subsystem-tagged JSONL + console logger with configurable verbosity."""

    def __init__(
        self,
        jsonl_path: Optional[Union[str, Path]] = None,
        level: Union[str, int] = "INFO",
        allowed_subsystems: Optional[Iterable[str]] = None,
        console_stream: Optional[TextIO] = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        _, self.min_level = _normalize_level(level)
        self.allowed_subsystems = set(allowed_subsystems) if allowed_subsystems is not None else None
        self.console_stream = console_stream if console_stream is not None else sys.stderr

    def set_level(self, level: Union[str, int]) -> None:
        _, self.min_level = _normalize_level(level)

    def log(
        self,
        level: Union[str, int],
        subsystem: str,
        event: str,
        **fields: Any,
    ) -> Optional[Dict[str, Any]]:
        level_name, level_val = _normalize_level(level)
        if level_val < self.min_level:
            return None
        if self.allowed_subsystems is not None and subsystem not in self.allowed_subsystems:
            return None

        record: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": level_name,
            "subsystem": subsystem,
            "event": event,
            "data": fields,
        }
        line = json.dumps(record, ensure_ascii=False)

        if self.jsonl_path is not None:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        if self.console_stream is not None:
            self.console_stream.write(f"[{level_name}] [{subsystem}] {event} {json.dumps(fields)}\n")

        return record

    def debug(self, subsystem: str, event: str, **fields: Any) -> Optional[Dict[str, Any]]:
        return self.log("DEBUG", subsystem, event, **fields)

    def info(self, subsystem: str, event: str, **fields: Any) -> Optional[Dict[str, Any]]:
        return self.log("INFO", subsystem, event, **fields)

    def warning(self, subsystem: str, event: str, **fields: Any) -> Optional[Dict[str, Any]]:
        return self.log("WARNING", subsystem, event, **fields)

    def error(self, subsystem: str, event: str, **fields: Any) -> Optional[Dict[str, Any]]:
        return self.log("ERROR", subsystem, event, **fields)


def read_jsonl(path: Union[str, Path], subsystem: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read and parse a JSONL log file, optionally filtering by subsystem."""
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if subsystem is None or rec.get("subsystem") == subsystem:
                records.append(rec)
    return records


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = Path(tmpdir) / "runtime.jsonl"
        console_buf = io.StringIO()
        logger = JsonlRuntimeLogger(
            jsonl_path=log_file,
            level="INFO",
            allowed_subsystems={"engine", "registry"},
            console_stream=console_buf,
        )

        # Filtered out by level
        assert logger.debug("engine", "debug_trace", step=1) is None
        # Filtered out by subsystem
        assert logger.info("network", "ignored_event", port=8080) is None
        # Emitted
        logger.info("engine", "prefill_done", tokens=16)
        logger.warning("registry", "missing_shard", shard="model-002.safetensors")

        all_recs = read_jsonl(log_file)
        assert len(all_recs) == 2
        assert [r["subsystem"] for r in all_recs] == ["engine", "registry"]
        assert len(read_jsonl(log_file, subsystem="engine")) == 1
        assert "[INFO] [engine] prefill_done" in console_buf.getvalue()

    print("ATLAS-011 PASS: JSONL runtime logger verified JSON validity and subsystem filtering.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
