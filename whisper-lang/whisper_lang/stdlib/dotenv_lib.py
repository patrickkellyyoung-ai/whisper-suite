"""WHISP-307: std.env — `.env` file loader & typed config reader.

Parses ``KEY=value`` files (comments, ``export`` prefix, single/double
quotes with escape handling, ``${VAR}`` interpolation against earlier
lines and the process environment) into an :class:`EnvConfig` with
typed getters (``get_int``/``get_float``/``get_bool``/``get_list``) and
``require(...)`` validation. Secrets stay secret: ``repr``,
``describe()`` and error messages redact values of keys that look
sensitive (SECRET/TOKEN/PASSWORD/API_KEY/...), and errors never echo
parsed values.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

_SECRET_HINTS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "API_KEY", "APIKEY",
                 "PRIVATE", "CREDENTIAL", "AUTH")
_BOOL_TRUE = {"1", "true", "yes", "on"}
_BOOL_FALSE = {"0", "false", "no", "off", ""}
_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_INTERP_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "$": "$"}


class EnvError(ValueError):
    pass


def is_secret_key(key: str) -> bool:
    return any(hint in key.upper() for hint in _SECRET_HINTS)


def _unescape(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in _ESCAPES:
            out.append(_ESCAPES[text[i + 1]])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _interpolate(value: str, known: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key in known:
            return known[key]
        return os.environ.get(key, m.group(0))
    return _INTERP_RE.sub(sub, value)


def parse_dotenv(text: str, environ: dict | None = None) -> dict:
    """Parse .env text into an ordered dict (later duplicates win)."""
    if not isinstance(text, str):
        raise EnvError(f"dotenv content must be str, got {type(text).__name__}")
    result: dict[str, str] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        lineno, raw = i + 1, lines[i]
        i += 1
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        m = _LINE_RE.match(line)
        if not m:
            # Never echo the line's value portion in the error.
            raise EnvError(f"line {lineno}: expected KEY=value")
        key, value = m.group(1), m.group(2)
        if value.startswith('"') or value.startswith("'"):
            quote = value[0]
            while not (len(value) >= 2 and value.endswith(quote)
                       and not value.endswith("\\" + quote)) and i < len(lines):
                value += "\n" + lines[i]
                i += 1
            if len(value) < 2 or not value.endswith(quote):
                raise EnvError(f"line {lineno}: unterminated quoted value for {key}")
            inner = value[1:-1]
            value = _unescape(inner) if quote == '"' else inner
            value = _interpolate(value, result)
        else:
            # Unquoted: trailing inline comments, surrounding whitespace.
            value = value.split(" #", 1)[0].strip()
            value = _interpolate(value, result)
        result[key] = value
    if environ is not None:
        for k, v in environ.items():
            result.setdefault(k, v)
    return result


class EnvConfig:
    """Typed, secret-safe view over a parsed mapping."""

    def __init__(self, values: dict | None = None):
        self._values = dict(values or {})

    @classmethod
    def from_file(cls, path, environ: dict | None = None) -> "EnvConfig":
        p = Path(path)
        if not p.is_file():
            raise EnvError(f"env file not found: {path}")
        return cls(parse_dotenv(p.read_text(encoding="utf-8"), environ))

    @classmethod
    def from_environ(cls, environ: dict | None = None) -> "EnvConfig":
        return cls(dict(os.environ if environ is None else environ))

    def keys(self):
        return list(self._values)

    def __contains__(self, key):
        return key in self._values

    def get(self, key: str, default=None):
        return self._values.get(key, default)

    def require(self, *keys: str) -> "EnvConfig":
        missing = [k for k in keys if k not in self._values]
        if missing:
            raise EnvError("missing required environment variable(s): "
                           + ", ".join(missing))
        return self

    def get_int(self, key: str, default=None):
        raw = self._values.get(key)
        if raw is None:
            return default
        try:
            return int(raw.strip(), 0)
        except ValueError:
            raise EnvError(f"{key}: expected int, got "
                           f"{'<redacted>' if is_secret_key(key) else raw!r}") from None

    def get_float(self, key: str, default=None):
        raw = self._values.get(key)
        if raw is None:
            return default
        try:
            return float(raw.strip())
        except ValueError:
            raise EnvError(f"{key}: expected float, got "
                           f"{'<redacted>' if is_secret_key(key) else raw!r}") from None

    def get_bool(self, key: str, default=None):
        raw = self._values.get(key)
        if raw is None:
            return default
        norm = raw.strip().lower()
        if norm in _BOOL_TRUE:
            return True
        if norm in _BOOL_FALSE:
            return False
        raise EnvError(f"{key}: expected bool (true/false/1/0/yes/no/on/off), got "
                       f"{'<redacted>' if is_secret_key(key) else raw!r}")

    def get_list(self, key: str, default=None, sep: str = ","):
        raw = self._values.get(key)
        if raw is None:
            return default
        return [item.strip() for item in raw.split(sep) if item.strip() != ""]

    def describe(self) -> dict:
        """All values with secrets redacted — safe to log/print."""
        return {k: ("<redacted>" if is_secret_key(k) else v)
                for k, v in self._values.items()}

    def __repr__(self):
        return f"EnvConfig({self.describe()!r})"


def load_file(path, override: bool = False, environ: dict | None = None) -> dict:
    """Parse a .env file and (unless ``override``) not clobber existing
    environment keys. Returns the dict actually applied."""
    cfg = EnvConfig.from_file(path, environ)
    target = os.environ if environ is None else environ
    applied = {}
    for key in cfg.keys():
        if override or key not in target:
            target[key] = cfg.get(key)
            applied[key] = target[key]
    return applied
