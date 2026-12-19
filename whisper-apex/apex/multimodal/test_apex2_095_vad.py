"""Verify sample-time VAD behavior with real PCM waveforms."""
import math
import struct

import pytest

from vad_detector import VoiceActivityDetector


def frame(amplitude):
    return struct.pack(
        "<320h",
        *(round(amplitude * math.sin(2 * math.pi * 200 * n / 16_000)) for n in range(320)),
    )


def test_fragmented_frames_send_once_after_trailing_silence():
    voice, silence = frame(4500), frame(0)
    detector = VoiceActivityDetector(speech_ms=40, silence_ms=60)
    assert detector.feed(voice[:154]) == []
    assert detector.feed(voice[154:] + voice) == ["speech_start"]
    assert detector.feed(silence * 2) == []
    assert detector.feed(silence * 8) == ["auto_send"]
    assert detector.feed(silence * 8) == []


def test_hysteresis_keeps_quiet_speech_active_and_allows_next_utterance():
    voice, quiet, silence = frame(4500), frame(420), frame(0)
    detector = VoiceActivityDetector(speech_ms=40, silence_ms=40)
    assert detector.feed(quiet * 3 + voice + silence) == []
    assert detector.feed(voice * 2 + silence + quiet + silence) == ["speech_start"]
    assert detector.feed(silence + voice * 2 + silence * 2) == [
        "auto_send", "speech_start", "auto_send"
    ]


def test_dc_offset_does_not_trigger_and_reset_discards_partial_state():
    voice = frame(4500)
    detector = VoiceActivityDetector(speech_ms=21, silence_ms=21)
    assert detector.feed(struct.pack("<h", 13_500) * 960) == []
    assert detector.feed(voice + voice[:320]) == []
    detector.reset()
    assert detector.feed(voice) == []
    with pytest.raises(ValueError, match="complete 16-bit samples"):
        detector.feed(b"\0")
    assert detector.feed(voice) == ["speech_start"]
