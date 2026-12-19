"""WHISP-417 acceptance: `whisper doctor --py` inspection & exit codes."""
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.doctor_py import (  # noqa: E402
    format_report, inspect_module, inspect_python, main, run_doctor_py,
)
from whisper_lang.cli.main import main as cli_main  # noqa: E402

FAKE = "definitely_missing_doctor417"


def test_inspect_present_stdlib_modules():
    report = inspect_python(["json", "math"])
    assert report.healthy is True and report.problems == []
    by_name = {m.name: m for m in report.modules}
    assert by_name["json"].found is True
    assert by_name["math"].location  # origin or search location recorded
    assert report.python_version.startswith(
        f"{sys.version_info.major}.{sys.version_info.minor}")
    assert report.executable == sys.executable


def test_missing_module_report_and_remedy():
    rep = inspect_module(FAKE)
    assert rep.found is False
    assert rep.remedy == f"whisper pkg py-add {FAKE}"
    sklearn = inspect_module("sklearn")
    if not sklearn.found:
        assert sklearn.remedy == "whisper pkg py-add scikit-learn"
    report = inspect_python([FAKE])
    assert report.healthy is False
    assert any(FAKE in p for p in report.problems)


def test_format_report_text():
    report = inspect_python(["json", FAKE])
    text = format_report(report)
    assert "pyimport doctor" in text
    assert "OK" in text and "json" in text
    assert "MISSING" in text and f"whisper pkg py-add {FAKE}" in text
    assert "problems found" in text


def test_run_doctor_exit_codes_and_json():
    out = io.StringIO()
    assert run_doctor_py(["json"], out=out) == 0
    assert "healthy" in out.getvalue()

    out2 = io.StringIO()
    assert run_doctor_py([FAKE], out=out2) == 1
    assert FAKE in out2.getvalue()

    out3 = io.StringIO()
    assert run_doctor_py(["json"], out=out3, as_json=True) == 0
    payload = json.loads(out3.getvalue())
    assert payload["healthy"] is True
    assert payload["modules"][0]["name"] == "json"
    assert "python_version" in payload and "venv" in payload


def test_module_main_and_cli_doctor_py(capsys, monkeypatch):
    assert main(["--module", "json,math"]) == 0
    assert "healthy" in capsys.readouterr().out
    # CLI integration: `whisper doctor --py --py-module json` exits 0.
    assert cli_main(["doctor", "--py", "--py-module", "json"]) == 0
    out = capsys.readouterr().out
    assert "pyimport doctor" in out and "json" in out
    # And a missing module flips the CLI exit code to 1.
    assert cli_main(["doctor", "--py", "--py-module", FAKE]) == 1
    assert "MISSING" in capsys.readouterr().out
    # Plain doctor (no --py) still works.
    assert cli_main(["doctor"]) == 0
    assert "Whisper Lang" in capsys.readouterr().out


def test_venv_detection_reported(tmp_path, monkeypatch):
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_bytes(b"")
    (venv / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", "")  # ensure active-env doesn't shadow
    report = inspect_python([], start_dir=tmp_path)
    assert report.venv_kind == "venv"
    assert report.venv_prefix == str(venv)
    assert "Environment : venv" in format_report(report)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: python/venv/module inspection, remedies, JSON mode, CLI --py wired")
        print("WHISP-417 PASS: Whisper `pyimport` inspector (`whisper doctor --py`)")
    raise SystemExit(rc)
