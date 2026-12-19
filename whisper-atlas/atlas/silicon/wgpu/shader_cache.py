"""Atomic validated WGSL records; native pipelines are rebuilt, not serialized."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
from typing import Any

import wgpu

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.wgpu_driver import WgpuComputeDriver

LOGGER = logging.getLogger(__name__)
_TARGETS = {"Vulkan": "SPIR-V", "D3D12": "DXIL", "Metal": "MSL", "OpenGL": "GLSL"}


class ShaderCacheError(RuntimeError):
    """A cache record is corrupt or native shader validation failed."""


@dataclass(frozen=True)
class CachedShader:
    pipeline: Any
    key: str
    path: Path
    disk_hit: bool
    native_target: str


class ShaderCache:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def compile(
        self, driver: WgpuComputeDriver, source: str, entry_point: str = "main",
    ) -> CachedShader:
        if not source.strip() or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", entry_point):
            raise ValueError("provide nonempty WGSL and a valid entry-point identifier")
        target = _TARGETS.get(driver.info.backend_type)
        if target is None:
            raise ValueError(f"unsupported native validation backend: {driver.info.backend_type}")
        record = {
            "schema": 1, "source": source, "entry_point": entry_point,
            "environment": {"adapter": asdict(driver.info), "features": sorted(driver.device.features),
                            "wgpu_version": wgpu.__version__},
            "validation": {"target": target, "method": "wgpu-native create_compute_pipeline"},
        }
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        key = hashlib.sha256(encoded).hexdigest()
        path = self.directory / f"{key}.json"
        with self._lock:
            hit = path.exists()
            if hit:
                try:
                    stored = json.loads(path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, UnicodeError) as exc:
                    LOGGER.exception("Corrupt shader cache record %s", path)
                    raise ShaderCacheError(f"corrupt shader cache record: {path}") from exc
                if stored != record:
                    LOGGER.error("Shader cache identity mismatch: %s", path)
                    raise ShaderCacheError(f"shader cache identity mismatch: {path}")
            try:
                pipeline = driver.compile_compute(source, entry_point=entry_point)
            except (wgpu.GPUError, RuntimeError) as exc:
                LOGGER.exception("WGSL %s validation failed (%s, entry %s)",
                                 target, driver.info.device, entry_point)
                raise ShaderCacheError(
                    f"{target} validation failed on {driver.info.device}, entry {entry_point}: {exc}"
                ) from exc
            if not hit:
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="wb", dir=self.directory, prefix=f"{key}.", suffix=".pending", delete=False,
                    ) as stream:
                        temporary = Path(stream.name)
                        stream.write(encoded)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                finally:
                    if temporary is not None and temporary.exists():
                        temporary.unlink()
        return CachedShader(pipeline, key, path, hit, target)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_152_shader_cache.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_152_SHADER_CACHE_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
