import io
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib import color_lib as color


def test_real_ansi_sequences_combination_and_nested_reset(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert color.green("ok", enabled=True) == "\x1b[32mok\x1b[0m"
    assert color.red("error", enabled=True) == "\x1b[31merror\x1b[0m"
    assert color.bold("title", enabled=True) == "\x1b[1mtitle\x1b[0m"
    combined = color.style("value", "bold", "green", "bold", enabled=True)
    assert combined == "\x1b[1;32mvalue\x1b[0m"
    nested = color.green("a" + color.bold("b", enabled=True) + "c", enabled=True)
    assert nested == "\x1b[32ma\x1b[1mb\x1b[0m\x1b[32mc\x1b[0m"
    assert color.strip(nested) == "abc"


def test_no_color_overrides_explicit_enable_and_strips_nested_ansi(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert color.green("ok", enabled=True) == "ok"
    assert color.bold("\x1b[31mred\x1b[0m", enabled=True) == "red"
    assert color.supports_color(environ={"NO_COLOR": "yes"}) is False
    monkeypatch.setenv("NO_COLOR", "")
    assert color.green("ok", enabled=True).startswith("\x1b[32m")


def test_stdout_redirection_and_dumb_term_are_plain(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stream)
    assert color.red("literal") == "literal"
    assert not color.supports_color(stream, environ={})
    assert not color.supports_color(stream, environ={"TERM": "dumb"})
    assert color.style("already plain", enabled=False) == "already plain"


@pytest.mark.parametrize(("no_color", "force", "expected"), [
    ("", False, "piped\n"),
    ("", True, "\x1b[32mpiped\x1b[0m\n"),
    ("1", True, "piped\n"),
])
def test_real_piped_child_process_never_emits_auto_ansi(no_color, force, expected):
    code = ("from whisper_lang.stdlib.color_lib import green; "
            f"print(green('piped', enabled={True if force else None!r}))")
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=20,
        env={**os.environ, "PYTHONPATH": str(ROOT), "NO_COLOR": no_color, "TERM": "xterm"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected


def test_strip_hyperlink_escapes_preserves_visible_text_and_unicode():
    linked = "\x1b]8;;https://example.invalid\x1b\\caf\u00e9\x1b]8;;\x1b\\"
    assert color.strip(linked) == "caf\u00e9"
    assert color.strip("\x1b[1;31merror\x1b[0m") == "error"
    with pytest.raises(ValueError):
        color.style("x", "nonexistent", enabled=True)
    with pytest.raises(TypeError):
        color.green(42)
    with pytest.raises(TypeError):
        color.green("x", enabled="true")


def test_real_whisper_program_can_style_and_remove_ansi(monkeypatch):
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    monkeypatch.delenv("NO_COLOR", raising=False)
    source = """
pyimport whisper_lang.stdlib.color_lib as color
fn main():
    let styled = color.bold(color.green("Whisper", enabled=True), enabled=True)
    return color.strip(styled)
"""
    assert execute_wh_with_pyimport(source) == "Whisper"
