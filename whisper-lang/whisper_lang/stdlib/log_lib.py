"""WHISP-305: std.log — structured console & JSONL file logger.

``log.debug/info/warn/error(msg, **fields)`` with level filtering,
key-value fields, child loggers carrying bound context, a human
readable console sink, and a rotating JSONL file sink (size-triggered
``.1``/``.2`` backups). Every record carries an ISO timestamp, level,
logger name and message; structured fields merge into the JSON record
(reserved keys are namespaced, never overwritten).
"""
from __future__ import annotations

import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "WARNING": 30, "ERROR": 40}
_RESERVED = {"ts", "level", "logger", "msg"}
_DEFAULT_CLOCK = lambda: datetime.now(timezone.utc)  # noqa: E731


def _level_value(level) -> int:
    if isinstance(level, int):
        return level
    key = str(level).upper()
    if key not in LEVELS:
        raise ValueError(f"unknown log level {level!r}; expected one of {sorted(LEVELS)}")
    return LEVELS[key]


def _level_name(value: int) -> str:
    return {10: "DEBUG", 20: "INFO", 30: "WARN", 40: "ERROR"}.get(value, str(value))


def _fmt_value(v) -> str:
    if isinstance(v, str) and v and all(c.isalnum() or c in "._-/" for c in v):
        return v
    return repr(v)


class ConsoleSink:
    """Human-readable lines: ``<ts> LEVEL logger message k=v ...``"""

    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stderr
        self._lock = threading.Lock()

    def emit(self, record: dict) -> None:
        fields = {k: v for k, v in record.items() if k not in _RESERVED}
        tail = "".join(f" {k}={_fmt_value(v)}" for k, v in fields.items())
        line = f"{record['ts']} {record['level']:<5} {record['logger']} {record['msg']}{tail}"
        with self._lock:
            self.stream.write(line + "\n")
            self.stream.flush()


class JsonlSink:
    """One JSON object per line, with size-based rotation to ``.1``, ``.2``..."""

    def __init__(self, path, max_bytes: int = 1_000_000, backups: int = 3):
        if max_bytes <= 0 or backups < 0:
            raise ValueError("max_bytes must be positive and backups >= 0")
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.backups = backups
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _rotated(self, n: int) -> Path:
        return self.path.with_suffix(self.path.suffix + f".{n}")

    def _rotate(self) -> None:
        if self.backups == 0:
            self.path.unlink(missing_ok=True)
            return
        for n in range(self.backups - 1, 0, -1):
            src = self._rotated(n)
            if src.exists():
                src.replace(self._rotated(n + 1))
        self.path.replace(self._rotated(1))

    def emit(self, record: dict) -> None:
        line = json.dumps(record, default=str, sort_keys=False) + "\n"
        data = line.encode("utf-8")
        with self._lock:
            size = self.path.stat().st_size if self.path.exists() else 0
            if size > 0 and size + len(data) > self.max_bytes:
                self._rotate()
            with self.path.open("ab") as fh:
                fh.write(data)


class Logger:
    def __init__(self, name: str = "root", level="INFO", sinks=None,
                 context: dict | None = None, clock=None):
        self.name = name
        self.level = _level_value(level)
        self.sinks = list(sinks) if sinks is not None else [ConsoleSink()]
        self.context = dict(context or {})
        self._clock = clock or _DEFAULT_CLOCK

    def child(self, **fields) -> "Logger":
        return Logger(self.name, self.level, self.sinks,
                      {**self.context, **fields}, clock=self._clock)

    def set_level(self, level) -> None:
        self.level = _level_value(level)

    def is_enabled_for(self, level) -> bool:
        return _level_value(level) >= self.level

    def log(self, level_name, msg: str, **fields) -> dict | None:
        value = _level_value(level_name)
        if value < self.level:
            return None
        record = {
            "ts": self._clock().isoformat(),
            "level": _level_name(value),
            "logger": self.name,
            "msg": str(msg),
        }
        for k, v in {**self.context, **fields}.items():
            record[f"f_{k}" if k in _RESERVED else k] = v
        for sink in self.sinks:
            sink.emit(record)
        return record

    def debug(self, msg, **fields):
        return self.log("DEBUG", msg, **fields)

    def info(self, msg, **fields):
        return self.log("INFO", msg, **fields)

    def warn(self, msg, **fields):
        return self.log("WARN", msg, **fields)

    def error(self, msg, **fields):
        return self.log("ERROR", msg, **fields)

    def exception(self, msg, exc: BaseException, **fields):
        fields.setdefault("error_type", type(exc).__name__)
        fields.setdefault("error", str(exc))
        return self.log("ERROR", msg, **fields)


# Module-level convenience logger mirroring `log.info(...)` style.
default_logger = Logger("root")
debug, info, warn, error = default_logger.debug, default_logger.info, default_logger.warn, default_logger.error


def get_logger(name: str = "root", **kwargs) -> Logger:
    return Logger(name, **kwargs)
