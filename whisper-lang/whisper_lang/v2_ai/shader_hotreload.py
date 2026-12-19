"""Poll a shader source and replace the active WebGPU pipeline on valid edits."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Generic, TypeVar

if TYPE_CHECKING:
    from wgpu import GPUComputePipeline, GPUDevice

Pipeline = TypeVar("Pipeline")


class ShaderCompileError(ValueError):
    """Source extraction or compilation failed for this revision."""


@dataclass(frozen=True)
class ReloadResult(Generic[Pipeline]):
    active: Pipeline | None
    revision: int
    changed: bool = False
    error: str | None = None


class ShaderHotReload(Generic[Pipeline]):
    """Call poll from the development loop before encoding the next dispatch."""

    def __init__(self, path: str | Path, compile_source: Callable[[str], Pipeline]) -> None:
        self.path = Path(path)
        self._compile = compile_source
        self._last_attempt: bytes | None = None
        self._active: Pipeline | None = None
        self._revision = 0
        self._compile_error: str | None = None

    def poll(self, *, force: bool = False) -> ReloadResult[Pipeline]:
        try:
            data = self.path.read_bytes()
        except OSError as exc:
            return ReloadResult(self._active, self._revision, error=f"{self.path}: {exc}")

        digest = sha256(data).digest()
        if not force and digest == self._last_attempt:
            return ReloadResult(self._active, self._revision, error=self._compile_error)
        try:
            pipeline = self._compile(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, ShaderCompileError) as exc:
            self._last_attempt = digest
            self._compile_error = f"{self.path}: {exc}"
            return ReloadResult(self._active, self._revision, error=self._compile_error)
        self._last_attempt = digest
        self._compile_error = None
        self._active = pipeline
        self._revision += 1
        return ReloadResult(self._active, self._revision, changed=True)


def watch_compute_shader(
    path: str | Path,
    device: GPUDevice,
    *,
    entry_point: str = "main",
    extract_wgsl: Callable[[str], str] | None = None,
) -> ShaderHotReload[GPUComputePipeline]:
    """Watch raw WGSL, or a .wh source when supplied the frontend's WGSL extractor."""
    from wgpu import GPUValidationError

    def compile_source(source: str) -> GPUComputePipeline:
        code = source if extract_wgsl is None else extract_wgsl(source)
        try:
            module = device.create_shader_module(code=code, label=str(path))
            return device.create_compute_pipeline(
                label=str(path), layout="auto", compute={"module": module, "entry_point": entry_point},
            )
        except GPUValidationError as exc:
            raise ShaderCompileError(str(exc)) from exc

    return ShaderHotReload(path, compile_source)


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_032_shader_hotreload.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-032-R2 SHADER HOT RELOAD PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
