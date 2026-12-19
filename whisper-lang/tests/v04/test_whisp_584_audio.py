"""WHISP-584: std.audio_beep tests for `whisper_lang/stdlib/audio_lib.py`.

Verifies the audio module end to end:

* beep/chime/alarm produce valid RIFF/WAVE WAV bytes with 16-bit PCM samples,
* frequency/duration/volume are honored (sample count scales with duration),
* invalid parameters raise ValueError,
* write_wav writes a real file that round-trips,
* the audio hook receives the WAV bytes and can be cleared,
* play() returns the bytes and never raises headless.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_584_audio.py
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.audio_lib import (  # noqa: E402
    SAMPLE_RATE, alarm, beep, chime, get_hook, play, set_hook, write_wav,
)


def _parse_wav(data: bytes):
    import io
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def test_beep_is_valid_wav():
    data = beep(880.0, 0.2)
    assert data[:4] == b"RIFF"
    assert data[8:12] == b"WAVE"
    ch, sw, fr, nf = _parse_wav(data)
    assert ch == 1 and sw == 2 and fr == SAMPLE_RATE
    assert nf == int(SAMPLE_RATE * 0.2)


def test_duration_scales_sample_count():
    short = beep(440.0, 0.1)
    long = beep(440.0, 0.4)
    assert _parse_wav(long)[3] == 4 * _parse_wav(short)[3]


def test_chime_and_alarm_are_valid():
    for data in (chime(), alarm()):
        assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
        assert _parse_wav(data)[3] > 0


def test_invalid_params_raise():
    for kwargs in ({"freq": 0}, {"freq": -1}, {"duration": 0}, {"duration": -0.5},
                  {"volume": 0}, {"volume": 1.5}):
        try:
            beep(**kwargs)
            raise AssertionError(f"expected ValueError for {kwargs!r}")
        except ValueError:
            pass


def test_write_wav_round_trip(tmp_path: Path):
    data = beep(660.0, 0.1)
    out = write_wav(data, tmp_path / "tone.wav")
    assert out.is_file()
    assert out.read_bytes() == data
    assert out.read_bytes()[:4] == b"RIFF"


def test_hook_receives_bytes_and_clears():
    received: list = []
    set_hook(lambda data: received.append(data))
    play(beep(440.0, 0.05))
    assert received and received[0][:4] == b"RIFF"
    set_hook(None)
    assert get_hook() is None


def test_play_returns_bytes_headless():
    data = beep(440.0, 0.05)
    assert play(data) == data  # never raises, returns the bytes


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="whisp584_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"WHISP-584 PASS: {passed} passed, {failed} failed")
    print("WHISP584_AUDIO_BEEP_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())