"""Day 0 smoke test for Whisper Lang workspace."""
import whisper_lang


def test_day0_whisper_lang():
    assert whisper_lang.__version__ == "0.1.0"
    assert whisper_lang.EXTENSION == ".wh"
