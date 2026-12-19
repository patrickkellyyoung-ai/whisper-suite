"""APEX2-092-R2 acceptance: local Whisper/STT speech-to-text adapter."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "multimodal"))

from stt_adapter import (
    STTAdapter,
    STTResult,
    WhisperCppEngine,
    FasterWhisperEngine,
)


def test_adapter_registration():
    with tempfile.TemporaryDirectory() as tmp:
        adapter = STTAdapter(models_dir=Path(tmp) / "models")

        class MockEngine:
            def is_available(self):
                return True
            async def transcribe(self, audio_path):
                return STTResult(text="test", language="en", duration_seconds=0.1, engine="mock")

        adapter.register_engine("mock", MockEngine())
        assert "mock" in adapter.list_engines()
        assert adapter.get_engine("mock") is not None


def test_default_engine():
    with tempfile.TemporaryDirectory() as tmp:
        adapter = STTAdapter(models_dir=Path(tmp) / "models")

        class MockEngine:
            def is_available(self):
                return True
            async def transcribe(self, audio_path):
                return STTResult(text="test", language="en", duration_seconds=0.1, engine="mock")

        adapter.register_engine("mock", MockEngine())
        adapter.default_engine = "mock"
        assert adapter.get_engine() is not None


def test_model_listing():
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = Path(tmp) / "models"
        adapter = STTAdapter(models_dir=models_dir)
        (models_dir / "model.gguf").write_text("dummy")
        (models_dir / "model.bin").write_text("dummy")
        models = adapter.list_available_models()
        assert len(models) == 2


def test_transcribe_file():
    with tempfile.TemporaryDirectory() as tmp:
        adapter = STTAdapter(models_dir=Path(tmp) / "models")

        class MockEngine:
            def is_available(self):
                return True
            async def transcribe(self, audio_path):
                return STTResult(text="hello world", language="en", duration_seconds=0.1, engine="mock")

        adapter.register_engine("mock", MockEngine())
        adapter.default_engine = "mock"

        async def test():
            result = await adapter.transcribe_file(Path("dummy.wav"), engine="mock")
            assert result.text == "hello world"
            assert result.engine == "mock"

        asyncio.run(test())


def test_transcribe_pcm():
    with tempfile.TemporaryDirectory() as tmp:
        adapter = STTAdapter(models_dir=Path(tmp) / "models")

        class MockEngine:
            def is_available(self):
                return True
            async def transcribe(self, audio_path):
                return STTResult(text="pcm test", language="en", duration_seconds=0.1, engine="mock")

        adapter.register_engine("mock", MockEngine())
        adapter.default_engine = "mock"

        async def test():
            pcm = b"\x00\x00" * 16000  # 1 second of silence at 16kHz
            result = await adapter.transcribe_pcm(pcm, sample_rate=16000, engine="mock")
            assert result.text == "pcm test"
            assert result.engine == "mock"

        asyncio.run(test())


def test_whisper_cpp_engine_init():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model.gguf"
        model_path.write_text("dummy")
        engine = WhisperCppEngine(model_path, binary_path=Path("whisper-cli"), threads=4)
        assert engine.model_path == model_path
        assert engine.threads == 4


def test_faster_whisper_engine_init():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model"
        model_path.mkdir()
        engine = FasterWhisperEngine(model_path, device="cpu", compute_type="int8")
        assert engine.model_path == model_path
        assert engine.device == "cpu"


def test_stt_result_dataclass():
    result = STTResult(
        text="hello",
        language="en",
        duration_seconds=1.5,
        segments=[{"start": 0.0, "end": 1.5, "text": "hello"}],
        model="test",
        engine="test",
    )
    assert result.text == "hello"
    assert result.language == "en"
    assert result.duration_seconds == 1.5
    assert len(result.segments) == 1


def main():
    test_adapter_registration()
    test_default_engine()
    test_model_listing()
    test_transcribe_file()
    test_transcribe_pcm()
    test_whisper_cpp_engine_init()
    test_faster_whisper_engine_init()
    test_stt_result_dataclass()
    print("APEX2-092-R2_OK: local Whisper/STT adapter verified")


if __name__ == "__main__":
    main()