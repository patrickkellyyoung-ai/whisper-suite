"""Local Whisper/STT speech-to-text adapter for hands-free prompts in Whisper APEX v2.0 Studio.

Provides a unified interface for local speech-to-text engines (Whisper.cpp, faster-whisper,
WhisperX) with async transcription, model management, and APEX Studio integration.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Awaitable


@dataclass
class STTResult:
    """Result of a speech-to-text transcription."""
    text: str
    language: Optional[str]
    duration_seconds: float
    segments: List[Dict[str, Any]] = field(default_factory=list)
    model: str = ""
    engine: str = ""


class STTEngine:
    """Base class for STT engines."""

    def __init__(self, model_path: Path, **kwargs) -> None:
        self.model_path = Path(model_path)
        self.kwargs = kwargs

    async def transcribe(self, audio_path: Path) -> STTResult:
        raise NotImplementedError

    def is_available(self) -> bool:
        raise NotImplementedError


class WhisperCppEngine(STTEngine):
    """Whisper.cpp engine (ggml/gguf models)."""

    def __init__(
        self,
        model_path: Path,
        binary_path: Optional[Path] = None,
        threads: int = 4,
        language: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(model_path, **kwargs)
        self.binary_path = binary_path or Path("whisper-cli")
        self.threads = threads
        self.language = language

    def is_available(self) -> bool:
        try:
            result = subprocess.run(
                [str(self.binary_path), "--help"],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0
        except Exception:
            return False

    async def transcribe(self, audio_path: Path) -> STTResult:
        if not self.is_available():
            raise RuntimeError("whisper-cli not found in PATH")

        cmd = [
            str(self.binary_path),
            "-m", str(self.model_path),
            "-f", str(audio_path),
            "-t", str(self.threads),
            "-oj",  # JSON output
        ]
        if self.language:
            cmd.extend(["-l", self.language])

        start = time.time()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        duration = time.time() - start

        if proc.returncode != 0:
            raise RuntimeError(f"whisper-cli failed: {stderr.decode()}")

        try:
            data = json.loads(stdout.decode())
            text = data.get("text", "").strip()
            segments = data.get("segments", [])
            language = data.get("language")
        except json.JSONDecodeError:
            text = stdout.decode().strip()
            segments = []
            language = self.language

        return STTResult(
            text=text,
            language=language,
            duration_seconds=duration,
            segments=segments,
            model=str(self.model_path),
            engine="whisper.cpp",
        )


class FasterWhisperEngine(STTEngine):
    """faster-whisper engine (CTranslate2)."""

    def __init__(
        self,
        model_path: Path,
        device: str = "cpu",
        compute_type: str = "int8",
        language: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(model_path, **kwargs)
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = None

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                str(self.model_path),
                device=self.device,
                compute_type=self.compute_type,
            )

    async def transcribe(self, audio_path: Path) -> STTResult:
        if not self.is_available():
            raise RuntimeError("faster-whisper not installed")

        self._load_model()

        def _transcribe():
            segments, info = self._model.transcribe(
                str(audio_path),
                language=self.language,
                beam_size=5,
            )
            return list(segments), info

        start = time.time()
        segments, info = await asyncio.get_event_loop().run_in_executor(None, _transcribe)
        duration = time.time() - start

        text = " ".join(s.text for s in segments).strip()
        seg_data = [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in segments
        ]

        return STTResult(
            text=text,
            language=info.language,
            duration_seconds=duration,
            segments=seg_data,
            model=str(self.model_path),
            engine="faster-whisper",
        )


class STTAdapter:
    """Unified adapter for local STT engines with model management."""

    def __init__(
        self,
        models_dir: Path = Path("~/.config/apex/stt_models").expanduser(),
        default_engine: str = "whisper.cpp",
    ) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.default_engine = default_engine
        self._engines: Dict[str, STTEngine] = {}
        self._lock = threading.RLock()

    def register_engine(self, name: str, engine: STTEngine) -> None:
        with self._lock:
            self._engines[name] = engine

    def get_engine(self, name: Optional[str] = None) -> STTEngine:
        with self._lock:
            name = name or self.default_engine
            if name not in self._engines:
                raise ValueError(f"Engine {name!r} not registered")
            return self._engines[name]

    def list_engines(self) -> List[str]:
        with self._lock:
            return list(self._engines.keys())

    def list_available_models(self) -> List[Path]:
        return list(self.models_dir.glob("*.gguf")) + list(self.models_dir.glob("*.bin"))

    async def transcribe_file(
        self,
        audio_path: Path,
        engine: Optional[str] = None,
    ) -> STTResult:
        eng = self.get_engine(engine)
        return await eng.transcribe(audio_path)

    async def transcribe_pcm(
        self,
        pcm_data: bytes,
        sample_rate: int = 16000,
        engine: Optional[str] = None,
    ) -> STTResult:
        """Transcribe raw PCM16 audio data."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            try:
                with wave.open(str(tmp_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sample_rate)
                    wf.writeframes(pcm_data)
                return await self.transcribe_file(tmp_path, engine)
            finally:
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

    def auto_detect_engine(self) -> str:
        """Auto-detect the best available engine."""
        if "faster-whisper" in self._engines and self._engines["faster-whisper"].is_available():
            return "faster-whisper"
        if "whisper.cpp" in self._engines and self._engines["whisper.cpp"].is_available():
            return "whisper.cpp"
        raise RuntimeError("No STT engine available")


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        models_dir = Path(tmp) / "models"
        adapter = STTAdapter(models_dir=models_dir)

        # 1. Engine registration
        mock_engine = type("MockEngine", (STTEngine,), {
            "is_available": lambda self: True,
            "transcribe": lambda self, p: asyncio.coroutine(lambda: STTResult(
                text="hello world", language="en", duration_seconds=0.1,
                model="mock", engine="mock"
            ))(),
        })(Path("mock"))

        adapter.register_engine("mock", mock_engine)
        assert "mock" in adapter.list_engines()

        # 2. Transcribe with mock
        async def test_transcribe():
            result = await adapter.transcribe_file(Path("dummy.wav"), engine="mock")
            assert result.text == "hello world"
            assert result.engine == "mock"

        asyncio.run(test_transcribe())

        # 3. Default engine
        adapter.default_engine = "mock"
        assert adapter.get_engine() is mock_engine

        # 4. Model listing
        (models_dir / "model.gguf").write_text("dummy")
        models = adapter.list_available_models()
        assert len(models) == 1

    print("APEX2-092-R2_OK: local Whisper/STT adapter verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())