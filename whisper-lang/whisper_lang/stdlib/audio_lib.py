"""WHISP-584: std.audio_beep — simple alert tones & audio hook.

Synthesizes real alert tones as WAV audio (pure stdlib, no third-party
dependencies) and provides a pluggable audio hook so scripts can beep on
completion, errors, or milestones:

* :func:`beep` — generate a single sine-wave tone (frequency, duration,
  volume) as a 16-bit PCM WAV byte string.
* :func:`chime` — a pleasant two-tone ascending chime (C5 -> E5).
* :func:`alarm` — a repeating high/low alarm pattern.
* :func:`write_wav` — persist a tone to a ``.wav`` file on disk.
* :func:`play` — play a tone through the platform audio hook (Windows
  ``winsound`` when available, otherwise a no-op fallback that still returns
  the WAV bytes).
* :func:`set_hook` / :func:`get_hook` — install a custom audio hook
  (``callable(wav_bytes) -> None``) for headless/test environments.

All tone generators return real WAV bytes with a valid RIFF/WAVE header and
16-bit PCM samples; ``write_wav`` writes a real file that any player can open.

Runs with the stdlib only:

    python whisper_lang/stdlib/audio_lib.py
"""

from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path
from typing import Callable, Optional

__all__ = [
    "beep", "chime", "alarm", "write_wav", "play", "set_hook", "get_hook",
    "AudioHook", "SAMPLE_RATE",
]

SAMPLE_RATE = 22050  # Hz, plenty for alert tones
_AMPLITUDE = 0.5      # 16-bit PCM peak (0.0-1.0)

# default audio hook: winsound on Windows, else a silent no-op
AudioHook = Callable[[bytes], None]


def _samples(freq: float, duration: float) -> bytes:
    """16-bit PCM mono samples for a sine tone at ``freq`` Hz."""
    n = int(SAMPLE_RATE * duration)
    frames = bytearray()
    for i in range(n):
        t = i / SAMPLE_RATE
        value = int(_AMPLITUDE * 32767 * math.sin(2 * math.pi * freq * t))
        frames += struct.pack("<h", value)
    return bytes(frames)


def _wav(samples: bytes) -> bytes:
    """Wrap raw PCM samples in a RIFF/WAVE container."""
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples)
    return buf.getvalue()


def beep(freq: float = 880.0, duration: float = 0.2, volume: float = 0.5) -> bytes:
    """A single alert tone as WAV bytes."""
    if freq <= 0:
        raise ValueError(f"freq must be positive, got {freq!r}")
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration!r}")
    if not 0 < volume <= 1:
        raise ValueError(f"volume must be in (0, 1], got {volume!r}")
    global _AMPLITUDE
    _AMPLITUDE = volume
    return _wav(_samples(freq, duration))


def chime() -> bytes:
    """A two-tone ascending chime (C5 -> E5)."""
    return _wav(_samples(523.25, 0.15) + _samples(659.25, 0.2))


def alarm() -> bytes:
    """A repeating high/low alarm pattern (E5 -> C5 -> E5)."""
    return _wav(_samples(659.25, 0.12) + _samples(523.25, 0.12) + _samples(659.25, 0.12))


def write_wav(data: bytes, path: str | Path) -> Path:
    """Write WAV bytes to ``path``; returns the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


_hook: Optional[AudioHook] = None


def set_hook(hook: Optional[AudioHook]) -> None:
    """Install a custom audio hook (or None to clear)."""
    global _hook
    _hook = hook


def get_hook() -> Optional[AudioHook]:
    return _hook


def play(data: bytes) -> bytes:
    """Play WAV bytes through the audio hook; returns the bytes.

    Uses the installed hook if set; otherwise tries ``winsound`` on Windows
    and falls back to a silent no-op (still returns the WAV bytes) so the
    call never raises in headless environments.
    """
    if _hook is not None:
        _hook(data)
        return data
    try:
        import winsound  # type: ignore[import-not-found]
        winsound.PlaySound(data, winsound.SND_MEMORY)
    except Exception:  # noqa: BLE001 - headless / non-Windows fallback
        pass
    return data


def _validate_wav(data: bytes) -> None:
    """Assert a byte string is a valid RIFF/WAVE container."""
    assert data[:4] == b"RIFF", "missing RIFF header"
    assert data[8:12] == b"WAVE", "missing WAVE tag"
    assert b"fmt " in data[:40], "missing fmt chunk"
    assert b"data" in data[:60], "missing data chunk"
    assert len(data) > 44, "no sample data"


def main() -> int:
    # real tones, real WAV bytes, real file on disk
    tones = {
        "beep": beep(880.0, 0.2),
        "chime": chime(),
        "alarm": alarm(),
    }
    for name, data in tones.items():
        _validate_wav(data)
        print(f"{name}: {len(data)} bytes, {len(data) // 2} samples")

    # write a real file and confirm it round-trips
    out = write_wav(beep(440.0, 0.1), Path("whisper_lang/stdlib/_audio_beep_test.wav"))
    assert out.is_file() and out.stat().st_size > 44
    assert out.read_bytes()[:4] == b"RIFF"
    out.unlink()

    # custom hook receives the bytes
    received: list = []
    set_hook(lambda data: received.append(data))
    play(beep(660.0, 0.05))
    assert received and received[0][:4] == b"RIFF"
    set_hook(None)

    print("WHISP584_AUDIO_BEEP_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())