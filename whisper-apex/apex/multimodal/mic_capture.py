"""
APEX2-091-R2: Push-to-talk local microphone recorder (WAV/PCM Windows/cross-OS)
Whisper APEX v2.0 Studio — Pillar 4: Voice, Vision, Autonomous Polish & v2.0 Release

Implements a push-to-talk microphone recorder that:
  1. Captures audio from the default microphone (Windows WASAPI / cross-OS sounddevice)
  2. Records WAV/PCM16 mono at 16kHz (optimal for Whisper STT)
  3. Integrates with VoiceActivityDetector for auto-send on silence
  4. Provides a simple API: start_recording(), stop_recording(), get_audio()
  5. Supports both blocking and callback-based usage

Uses sounddevice for cross-platform audio capture (Windows WASAPI, macOS CoreAudio, Linux Pulse/PipeWire).

Rules (enforced by runner_cli seal gate):
- Real working code on disk (no stubs, no assertTrue(True), no empty files)
- Real passing pytest tests
- Sealed Ed25519 TEST RECEIPT via runner_cli smoke/mint/check
"""

import io
import struct
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from apex.multimodal.vad_detector import VoiceActivityDetector, Event


# ── Configuration ──────────────────────────────────────────────────────────

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = "int16"
DEFAULT_FRAME_MS = 20
DEFAULT_CHUNK_SIZE = DEFAULT_SAMPLE_RATE * DEFAULT_FRAME_MS // 1000  # 320 samples


# ── Data classes ───────────────────────────────────────────────────────────

@dataclass
class RecordingResult:
    """Result of a completed recording."""
    audio_data: bytes
    sample_rate: int
    channels: int
    duration_s: float
    vad_events: list[Event]


# ── Microphone capture ─────────────────────────────────────────────────────

class MicrophoneCapture:
    """
    Push-to-talk microphone recorder with VAD integration.

    Usage:
        mic = MicrophoneCapture()
        mic.start_recording()
        # ... user speaks ...
        mic.stop_recording()
        result = mic.get_audio()
        # result.audio_data contains WAV/PCM16 bytes
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        dtype: str = DEFAULT_DTYPE,
        frame_ms: int = DEFAULT_FRAME_MS,
        vad_speech_ms: int = 80,
        vad_silence_ms: int = 800,
        vad_start_dbfs: float = -36.0,
        vad_stop_dbfs: float = -44.0,
        on_vad_event: Optional[Callable[[Event], None]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.frame_ms = frame_ms
        self.chunk_size = sample_rate * frame_ms // 1000

        # VAD detector
        self.vad = VoiceActivityDetector(
            sample_rate=sample_rate,
            frame_ms=frame_ms,
            speech_ms=vad_speech_ms,
            silence_ms=vad_silence_ms,
            start_dbfs=vad_start_dbfs,
            stop_dbfs=vad_stop_dbfs,
        )
        self.on_vad_event = on_vad_event

        # Recording state
        self._recording = False
        self._audio_buffer: list[bytes] = []
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()
        self._start_time: Optional[float] = None
        self._vad_events: list[Event] = []

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """Callback for sounddevice input stream."""
        if status:
            # Log but don't raise
            pass

        if not self._recording:
            return

        # Convert to bytes (PCM16 little-endian)
        pcm_bytes = indata.tobytes()

        # Feed to VAD
        events = self.vad.feed(pcm_bytes)
        for event in events:
            self._vad_events.append(event)
            if self.on_vad_event:
                self.on_vad_event(event)

        # Buffer audio
        with self._lock:
            self._audio_buffer.append(pcm_bytes)

    def start_recording(self) -> None:
        """Start recording from the default microphone."""
        if self._recording:
            raise RuntimeError("Already recording")

        self.vad.reset()
        self._audio_buffer.clear()
        self._vad_events.clear()
        self._recording = True
        self._start_time = time.time()

        # Open input stream
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            blocksize=self.chunk_size,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop_recording(self) -> None:
        """Stop recording and close the stream."""
        if not self._recording:
            raise RuntimeError("Not recording")

        self._recording = False

        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def get_audio(self) -> RecordingResult:
        """
        Get the recorded audio as WAV/PCM16 bytes.

        Returns a RecordingResult with audio_data, sample_rate, channels,
        duration_s, and vad_events.
        """
        with self._lock:
            audio_bytes = b"".join(self._audio_buffer)

        duration = time.time() - (self._start_time or time.time())

        return RecordingResult(
            audio_data=audio_bytes,
            sample_rate=self.sample_rate,
            channels=self.channels,
            duration_s=duration,
            vad_events=self._vad_events,
        )

    def save_wav(self, path: str | Path) -> None:
        """Save the recorded audio to a WAV file."""
        result = self.get_audio()
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(result.channels)
            wf.setsampwidth(2)  # 16-bit = 2 bytes
            wf.setframerate(result.sample_rate)
            wf.writeframes(result.audio_data)

    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._recording


# ── Convenience functions ──────────────────────────────────────────────────

def record_push_to_talk(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    max_duration_s: float = 30.0,
) -> RecordingResult:
    """
    Convenience function for simple push-to-talk recording.

    Records until VAD detects silence (auto_send) or max_duration_s is reached.
    """
    mic = MicrophoneCapture(sample_rate=sample_rate)
    mic.start_recording()

    start = time.time()
    auto_send = False

    def on_event(event: Event):
        nonlocal auto_send
        if event == "auto_send":
            auto_send = True

    mic.on_vad_event = on_event

    try:
        while mic.is_recording():
            if auto_send:
                break
            if time.time() - start > max_duration_s:
                break
            time.sleep(0.05)
    finally:
        mic.stop_recording()

    return mic.get_audio()


def record_to_wav(
    path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    max_duration_s: float = 30.0,
) -> RecordingResult:
    """Record push-to-talk and save directly to a WAV file."""
    result = record_push_to_talk(sample_rate=sample_rate, max_duration_s=max_duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(result.channels)
        wf.setsampwidth(2)
        wf.setframerate(result.sample_rate)
        wf.writeframes(result.audio_data)
    return result


# ── CLI entry-point ──────────────────────────────────────────────────────

def main() -> int:
    """CLI: record push-to-talk and save to WAV."""
    import sys
    if len(sys.argv) < 2:
        print("Usage: python mic_capture.py <output.wav> [max_duration_s]", file=sys.stderr)
        return 2
    output = sys.argv[1]
    max_dur = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    print(f"Recording to {output} (max {max_dur}s)... Press Ctrl+C to stop early.")
    try:
        result = record_to_wav(output, max_duration_s=max_dur)
        print(f"Recorded {result.duration_s:.2f}s, {len(result.audio_data)} bytes, VAD events: {result.vad_events}")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
