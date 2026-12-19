"""Local TTS voice output engine: Windows SAPI, Piper (APEX2-093-R2).

TTSEngine turns text into a WAV file using the first available local backend:

- sapi:  Windows Speech API through PowerShell's System.Speech. It is on
         every Windows install, so it is the default on Windows.
- piper: the Piper neural TTS binary, run with --model and --output_file.
         It needs both the binary and the .onnx model on disk.

Kokoro is not included here: it has no stable CLI, so it is left for a later
ticket rather than being shimmed in.

Input is sanitized first: control characters are removed, whitespace is
collapsed, and text over MAX_CHARS is refused, not silently truncated. Text is
never interpolated into a shell command. It goes to SAPI through an environment
variable, and to Piper through stdin.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

MAX_CHARS = 4000
BACKEND_SAPI = "sapi"
BACKEND_PIPER = "piper"

ERR_EMPTY_TEXT = "empty_text"
ERR_TOO_LONG = "text_too_long"
ERR_NO_BACKEND = "no_backend"
ERR_SYNTH_FAILED = "synth_failed"

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"\s+")


class TTSError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def sanitize_text(text: str) -> str:
    """Remove control characters, collapse whitespace, and enforce the length cap."""
    if not isinstance(text, str):
        raise TTSError(ERR_EMPTY_TEXT, "text must be a string")
    cleaned = _SPACES.sub(" ", _CONTROL.sub("", text)).strip()
    if not cleaned:
        raise TTSError(ERR_EMPTY_TEXT, "nothing speakable after cleaning")
    if len(cleaned) > MAX_CHARS:
        raise TTSError(ERR_TOO_LONG, f"{len(cleaned)} chars is over the {MAX_CHARS} limit")
    return cleaned


@dataclass(frozen=True)
class WavInfo:
    channels: int
    sample_rate: int
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / float(self.sample_rate) if self.sample_rate else 0.0


def wav_info(path: Path) -> WavInfo:
    with wave.open(str(path), "rb") as w:
        return WavInfo(channels=w.getnchannels(), sample_rate=w.getframerate(), frames=w.getnframes())


def _sapi_available() -> bool:
    return sys.platform == "win32" and shutil.which("powershell") is not None


_SAPI_SCRIPT = (
    "Add-Type -AssemblyName System.Speech;"
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "$s.SetOutputToWaveFile($env:TTS_OUT);"
    "$s.Speak($env:TTS_TEXT);"
    "$s.Dispose();"
)


class TTSEngine:
    def __init__(self, piper_bin: Optional[str] = None, piper_model: Optional[Path] = None):
        self._piper_bin = piper_bin or shutil.which("piper")
        self._piper_model = Path(piper_model) if piper_model else None

    def available(self) -> List[str]:
        out = []
        if _sapi_available():
            out.append(BACKEND_SAPI)
        if self._piper_bin and self._piper_model and self._piper_model.is_file():
            out.append(BACKEND_PIPER)
        return out

    def choose(self, prefer: Optional[str] = None) -> str:
        avail = self.available()
        if prefer is not None:
            if prefer not in avail:
                raise TTSError(ERR_NO_BACKEND, f"{prefer} is not available here")
            return prefer
        if not avail:
            raise TTSError(ERR_NO_BACKEND, "no local TTS backend is installed")
        return avail[0]

    def synthesize(self, text: str, out_path: Path, prefer: Optional[str] = None) -> WavInfo:
        clean = sanitize_text(text)
        backend = self.choose(prefer)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        if backend == BACKEND_SAPI:
            self._run_sapi(clean, out)
        else:
            self._run_piper(clean, out)
        if not out.is_file() or out.stat().st_size == 0:
            raise TTSError(ERR_SYNTH_FAILED, f"{backend} produced no audio")
        return wav_info(out)

    def _run_sapi(self, text: str, out: Path) -> None:
        env = dict(os.environ, TTS_TEXT=text, TTS_OUT=str(out))
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _SAPI_SCRIPT],
            env=env, capture_output=True, text=True, timeout=120,
        )
        if res.returncode != 0:
            raise TTSError(ERR_SYNTH_FAILED, f"sapi exit {res.returncode}: {res.stderr.strip()[:300]}")

    def _run_piper(self, text: str, out: Path) -> None:
        argv = [self._piper_bin, "--model", str(self._piper_model), "--output_file", str(out)]
        res = subprocess.run(argv, input=text, capture_output=True, text=True, encoding="utf-8", timeout=120)
        if res.returncode != 0:
            raise TTSError(ERR_SYNTH_FAILED, f"piper exit {res.returncode}: {res.stderr.strip()[:300]}")


def main() -> int:
    """Run the APEX2-093-R2 suite and print the pass token only after pytest succeeds."""
    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_093_tts.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-093-R2 PASS: local TTS voice output (SAPI / Piper) verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
