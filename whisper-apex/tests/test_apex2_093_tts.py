"""Tests for APEX2-093-R2: local TTS voice output (SAPI / Piper)."""

import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.multimodal.tts_engine import (  # noqa: E402
    BACKEND_PIPER,
    BACKEND_SAPI,
    ERR_EMPTY_TEXT,
    ERR_NO_BACKEND,
    ERR_SYNTH_FAILED,
    ERR_TOO_LONG,
    MAX_CHARS,
    TTSEngine,
    TTSError,
    sanitize_text,
    wav_info,
)

IS_WINDOWS = sys.platform == "win32"


def write_wav(path: Path, seconds: float, rate: int = 16000, channels: int = 1) -> None:
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * frames * channels)


# ---- text sanitizing -------------------------------------------------------

def test_sanitize_collapses_whitespace_and_trims():
    assert sanitize_text("  hello \n\t  world  ") == "hello world"


def test_sanitize_removes_control_characters_but_keeps_unicode():
    assert sanitize_text("he\x00llo\x07 é中") == "hello é中"


@pytest.mark.parametrize("bad", ["", "   ", "\x00\x01\x02", "\n\t"])
def test_sanitize_rejects_nothing_speakable(bad):
    with pytest.raises(TTSError) as e:
        sanitize_text(bad)
    assert e.value.code == ERR_EMPTY_TEXT


def test_sanitize_rejects_non_string():
    with pytest.raises(TTSError) as e:
        sanitize_text(12)
    assert e.value.code == ERR_EMPTY_TEXT


def test_sanitize_refuses_over_length_instead_of_truncating():
    with pytest.raises(TTSError) as e:
        sanitize_text("a" * (MAX_CHARS + 1))
    assert e.value.code == ERR_TOO_LONG


def test_sanitize_accepts_exactly_the_limit():
    assert len(sanitize_text("a" * MAX_CHARS)) == MAX_CHARS


# ---- WAV inspection --------------------------------------------------------

def test_wav_info_reports_real_duration(tmp_path):
    p = tmp_path / "t.wav"
    write_wav(p, seconds=1.5, rate=16000, channels=1)
    info = wav_info(p)
    assert info.sample_rate == 16000
    assert info.channels == 1
    assert info.duration_s == pytest.approx(1.5)


def test_wav_info_stereo(tmp_path):
    p = tmp_path / "s.wav"
    write_wav(p, seconds=0.5, rate=22050, channels=2)
    info = wav_info(p)
    assert info.channels == 2
    assert info.duration_s == pytest.approx(0.5)


# ---- backend selection -----------------------------------------------------

def test_piper_needs_both_binary_and_model_on_disk(tmp_path):
    model = tmp_path / "voice.onnx"
    assert BACKEND_PIPER not in TTSEngine(piper_bin=sys.executable, piper_model=model).available()
    model.write_bytes(b"present")
    assert BACKEND_PIPER in TTSEngine(piper_bin=sys.executable, piper_model=model).available()


def test_preferring_an_unavailable_backend_is_refused():
    eng = TTSEngine(piper_bin=None, piper_model=None)
    eng.available = lambda: [BACKEND_SAPI] if IS_WINDOWS else []
    with pytest.raises(TTSError) as e:
        eng.choose(prefer=BACKEND_PIPER)
    assert e.value.code == ERR_NO_BACKEND


def test_no_backend_at_all_is_a_clear_error():
    eng = TTSEngine(piper_bin=None, piper_model=None)
    eng.available = lambda: []
    with pytest.raises(TTSError) as e:
        eng.choose()
    assert e.value.code == ERR_NO_BACKEND


def test_choose_prefers_sapi_over_piper_when_both_exist():
    eng = TTSEngine(piper_bin=None, piper_model=None)
    eng.available = lambda: [BACKEND_SAPI, BACKEND_PIPER]
    assert eng.choose() == BACKEND_SAPI


# ---- Piper synthesis through a real launcher process ----------------------
# The launcher is a .cmd shim on Windows (a shell script elsewhere) that runs a
# stand-in Piper written in Python. It takes the same arguments as Piper: --model,
# --output_file, and text on stdin.

FAKE_PIPER_SRC = r'''
import sys, wave
args = sys.argv[1:]
if "--model" not in args or "--output_file" not in args:
    sys.stderr.write("usage: --model M --output_file O\n")
    sys.exit(2)
out = args[args.index("--output_file") + 1]
text = sys.stdin.read()
mode = args[args.index("--model") + 1]
if "FAIL" in mode:
    sys.stderr.write("model load error\n")
    sys.exit(3)
if "EMPTY" in mode:
    open(out, "wb").close()
    sys.exit(0)
seconds = max(0.1, len(text) / 100.0)
w = wave.open(out, "wb")
w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
w.writeframes(b"\x00\x00" * int(seconds * 16000))
w.close()
'''


def make_piper(tmp_path: Path, model_name: str):
    """Create a fake piper launcher and a model file. Returns (launcher, model)."""
    script = tmp_path / "fake_piper.py"
    script.write_text(FAKE_PIPER_SRC, encoding="utf-8")
    model = tmp_path / f"{model_name}.onnx"
    model.write_bytes(b"model")
    if IS_WINDOWS:
        launcher = tmp_path / "piper.cmd"
        launcher.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        launcher = tmp_path / "piper"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    return launcher, model


def test_piper_synthesis_writes_wav_with_expected_length(tmp_path):
    launcher, model = make_piper(tmp_path, "voice")
    eng = TTSEngine(piper_bin=str(launcher), piper_model=model)
    out = tmp_path / "out" / "speech.wav"
    info = eng.synthesize("x" * 200, out, prefer=BACKEND_PIPER)  # 200 chars -> 2.0 s
    assert out.is_file()
    assert info.sample_rate == 16000
    assert info.duration_s == pytest.approx(2.0, abs=0.05)


def test_piper_nonzero_exit_becomes_synth_failed(tmp_path):
    launcher, model = make_piper(tmp_path, "FAIL_voice")
    eng = TTSEngine(piper_bin=str(launcher), piper_model=model)
    with pytest.raises(TTSError) as e:
        eng.synthesize("hello there", tmp_path / "x.wav", prefer=BACKEND_PIPER)
    assert e.value.code == ERR_SYNTH_FAILED
    assert "model load error" in e.value.message


def test_empty_output_file_is_not_accepted_as_speech(tmp_path):
    launcher, model = make_piper(tmp_path, "EMPTY_voice")
    eng = TTSEngine(piper_bin=str(launcher), piper_model=model)
    with pytest.raises(TTSError) as e:
        eng.synthesize("hello", tmp_path / "empty.wav", prefer=BACKEND_PIPER)
    assert e.value.code == ERR_SYNTH_FAILED


def test_synthesize_refuses_bad_text_before_touching_any_backend(tmp_path):
    eng = TTSEngine(piper_bin=None, piper_model=None)
    eng.available = lambda: [BACKEND_PIPER]
    with pytest.raises(TTSError) as e:
        eng.synthesize("   ", tmp_path / "nope.wav")
    assert e.value.code == ERR_EMPTY_TEXT
    assert not (tmp_path / "nope.wav").exists()


# ---- real Windows SAPI -----------------------------------------------------

@pytest.mark.skipif(not IS_WINDOWS, reason="SAPI is Windows-only")
def test_real_sapi_synthesis_produces_speech_audio(tmp_path):
    eng = TTSEngine(piper_bin=None, piper_model=None)
    out = tmp_path / "sapi.wav"
    info = eng.synthesize("Whisper APEX voice check.", out, prefer=BACKEND_SAPI)
    assert out.is_file() and out.stat().st_size > 1000
    assert info.duration_s > 0.5
    with open(out, "rb") as fh:
        assert fh.read(4) == b"RIFF"


@pytest.mark.skipif(not IS_WINDOWS, reason="SAPI is Windows-only")
def test_sapi_text_with_shell_metacharacters_is_spoken_not_executed(tmp_path):
    eng = TTSEngine(piper_bin=None, piper_model=None)
    canary = tmp_path / "pwned.txt"
    text = f'Say "hi" $(Set-Content -Path \'{canary}\' -Value x) `rm`'
    info = eng.synthesize(text, tmp_path / "tricky.wav", prefer=BACKEND_SAPI)
    assert info.duration_s > 0.1
    assert not canary.exists()
