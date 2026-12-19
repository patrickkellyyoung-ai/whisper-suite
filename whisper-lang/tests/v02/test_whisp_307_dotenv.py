"""WHISP-307 acceptance: .env parsing and typed getters (secret-safe)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dotenv_lib import (  # noqa: E402
    EnvConfig, EnvError, is_secret_key, load_file, parse_dotenv,
)

SECRET = "s3cr3t-value-do-not-print"

SAMPLE = f"""# comment line
APP_NAME=whisper
PORT=8080
export DEBUG=true
RATIO=0.25
HOSTS=alpha, beta ,gamma
API_SECRET={SECRET}
QUOTED="hello\\nworld"
SINGLE='literal\\ntext'
EMPTY=
BASE_DIR=/srv/app
LOG_DIR=${{BASE_DIR}}/logs
INLINE=plain # trailing comment
SPACED =  trimmed
"""


def test_parse_dotenv_full_sample():
    values = parse_dotenv(SAMPLE)
    assert values["APP_NAME"] == "whisper"
    assert values["DEBUG"] == "true"           # export prefix handled
    assert values["QUOTED"] == "hello\nworld"   # double-quote escapes
    assert values["SINGLE"] == "literal\\ntext"  # single quotes literal
    assert values["EMPTY"] == ""
    assert values["LOG_DIR"] == "/srv/app/logs"  # interpolation
    assert values["INLINE"] == "plain"           # inline comment stripped
    assert values["SPACED"] == "trimmed"


def test_parse_multiline_and_errors():
    values = parse_dotenv('MULTI="line1\nline2"\nAFTER=ok\n')
    assert values["MULTI"] == "line1\nline2" and values["AFTER"] == "ok"
    with pytest.raises(EnvError, match="line 2"):
        parse_dotenv("GOOD=1\nNOT AN ASSIGNMENT\n")
    with pytest.raises(EnvError, match="unterminated"):
        parse_dotenv('BAD="never closed\n')
    with pytest.raises(EnvError):
        parse_dotenv(None)  # type: ignore[arg-type]


def test_typed_getters_and_require():
    cfg = EnvConfig(parse_dotenv(SAMPLE))
    assert cfg.get("APP_NAME") == "whisper"
    assert cfg.get("MISSING", "fallback") == "fallback"
    assert cfg.get_int("PORT") == 8080
    assert cfg.get_int("MISSING", 42) == 42
    assert cfg.get_float("RATIO") == 0.25
    assert cfg.get_bool("DEBUG") is True
    assert cfg.get_list("HOSTS") == ["alpha", "beta", "gamma"]
    assert cfg.require("APP_NAME", "PORT") is cfg
    with pytest.raises(EnvError, match="missing required"):
        cfg.require("APP_NAME", "NOPE_A", "NOPE_B")
    bad = EnvConfig({"N": "abc", "F": "x"})  # type: ignore[arg-type]
    with pytest.raises(EnvError, match="expected int"):
        bad.get_int("N")
    with pytest.raises(EnvError, match="expected float"):
        bad.get_float("F")
    with pytest.raises(EnvError, match="expected bool"):
        bad.get_bool("N")


def test_bool_variants():
    cfg = EnvConfig({"A": "yes", "B": "OFF", "C": "1", "D": "no", "E": ""})
    assert cfg.get_bool("A") is True and cfg.get_bool("B") is False
    assert cfg.get_bool("C") is True and cfg.get_bool("D") is False
    assert cfg.get_bool("E") is False


def test_secrets_never_leak():
    cfg = EnvConfig(parse_dotenv(SAMPLE))
    assert is_secret_key("API_SECRET") and is_secret_key("db_password")
    assert not is_secret_key("APP_NAME")
    assert SECRET not in repr(cfg)
    assert SECRET not in str(cfg.describe())
    assert cfg.describe()["API_SECRET"] == "<redacted>"
    bad = EnvConfig({"API_TOKEN": "not-a-number"})
    with pytest.raises(EnvError) as caught:
        bad.get_int("API_TOKEN")
    assert "not-a-number" not in str(caught.value)  # redacted in errors too
    # Internal value still accessible programmatically.
    assert cfg.get("API_SECRET") == SECRET


def test_load_file_into_environ_no_clobber(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("W307_X=fromfile\nW307_Y=loaded\nAPI_SECRET=" + SECRET + "\n",
                        encoding="utf-8")
    environ = {"W307_X": "preexisting"}
    applied = load_file(env_file, environ=environ)
    assert environ["W307_X"] == "preexisting" and "W307_X" not in applied
    assert environ["W307_Y"] == "loaded" and applied["W307_Y"] == "loaded"
    load_file(env_file, override=True, environ=environ)
    assert environ["W307_X"] == "fromfile"
    with pytest.raises(EnvError, match="not found"):
        EnvConfig.from_file(tmp_path / "missing.env")
    monkeypatch.setenv("W307_PROC", "yes")
    assert EnvConfig.from_environ().get_bool("W307_PROC") is True


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: .env parsed (quotes/escapes/interpolation/comments); typed getters; secrets redacted")
        print("WHISP-307 PASS: std.env `.env` file loader & typed config reader")
    raise SystemExit(rc)
