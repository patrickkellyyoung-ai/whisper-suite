"""Frame-based voice activity and auto-send detection for microphone PCM16."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Literal

Event = Literal["speech_start", "auto_send"]


class VoiceActivityDetector:
    """Detect an utterance followed by silence, using mono little-endian PCM.

    Feed complete samples in arbitrary-sized chunks. `reset` discards buffered
    audio and timing state. Thresholds measure milliseconds of audio, not time
    between calls. This energy detector does not distinguish speech from noise.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        frame_ms: int = 20,
        speech_ms: int = 80,
        silence_ms: int = 800,
        start_dbfs: float = -36.0,
        stop_dbfs: float = -44.0,
    ) -> None:
        for value in (sample_rate, frame_ms, speech_ms, silence_ms):
            if type(value) is not int or value <= 0:
                raise ValueError("Sample rate and durations must be positive integers")
        if sample_rate * frame_ms % 1000:
            raise ValueError("Frame duration must correspond to a whole number of samples")
        if not -96 <= stop_dbfs < start_dbfs <= 0:
            raise ValueError("Require -96 <= stop_dbfs < start_dbfs <= 0")
        self._samples = sample_rate * frame_ms // 1000
        self._bytes = self._samples * 2
        self._start_frames = (speech_ms + frame_ms - 1) // frame_ms
        self._stop_frames = (silence_ms + frame_ms - 1) // frame_ms
        self._start_power = 32768**2 * 10 ** (start_dbfs / 10)
        self._stop_power = 32768**2 * 10 ** (stop_dbfs / 10)
        self.reset()

    def reset(self) -> None:
        self._pending = b""
        self._loud = self._quiet = 0
        self._active = False

    def feed(self, pcm: bytes) -> list[Event]:
        if len(pcm) % 2:
            raise ValueError("PCM16 input must contain complete 16-bit samples")
        data = self._pending + pcm
        complete = len(data) // self._bytes * self._bytes
        self._pending = data[complete:]
        events: list[Event] = []
        for offset in range(0, complete, self._bytes):
            samples = struct.iter_unpack("<h", data[offset : offset + self._bytes])
            total = squares = 0
            for (sample,) in samples:
                total += sample
                squares += sample * sample
            # Remove DC bias, which carries no acoustic energy.
            power = (squares - total * total / self._samples) / self._samples
            if self._active:
                self._quiet = self._quiet + 1 if power <= self._stop_power else 0
                if self._quiet >= self._stop_frames:
                    self._active = False
                    self._quiet = 0
                    events.append("auto_send")
            else:
                self._loud = self._loud + 1 if power >= self._start_power else 0
                if self._loud >= self._start_frames:
                    self._active = True
                    self._loud = 0
                    events.append("speech_start")
        return events


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_095_vad.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-095-R2 VAD PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
