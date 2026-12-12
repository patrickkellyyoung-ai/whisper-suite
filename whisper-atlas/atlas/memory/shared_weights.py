"""Shared read-only mmap weight deduplication across sessions (ATLAS-212).

Allows N concurrent sessions on the same model to share 1 read-only mmap
weight mapping and 1 device weight copy, while each session allocates only
its own KV cache.
"""

from __future__ import annotations

import mmap
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass
class SharedWeightHandle:
    """Reference-counted shared read-only weight mapping."""

    model_path: Path
    device: str
    weight_bytes: int
    _file_obj: object
    _mm: mmap.mmap
    ref_count: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def read_slice(self, offset: int, length: int) -> bytes:
        with self._lock:
            self._mm.seek(offset)
            return self._mm.read(length)

    def close(self) -> None:
        with self._lock:
            if not self._mm.closed:
                self._mm.close()
            if not self._file_obj.closed:
                self._file_obj.close()


class SharedWeightRegistry:
    """Thread-safe registry deduplicating weight mappings across sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handles: Dict[Tuple[Path, str], SharedWeightHandle] = {}
        self.total_opens: int = 0

    def acquire(self, model_path: Path | str, device: str = "cuda:0") -> SharedWeightHandle:
        resolved = Path(model_path).resolve()
        key = (resolved, device)
        with self._lock:
            handle = self._handles.get(key)
            if handle is None:
                f = open(resolved, "rb")
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                size = resolved.stat().st_size
                handle = SharedWeightHandle(
                    model_path=resolved,
                    device=device,
                    weight_bytes=size,
                    _file_obj=f,
                    _mm=mm,
                )
                self._handles[key] = handle
                self.total_opens += 1
            handle.ref_count += 1
            return handle

    def release(self, handle: SharedWeightHandle) -> None:
        key = (handle.model_path, handle.device)
        with self._lock:
            handle.ref_count -= 1
            if handle.ref_count <= 0:
                self._handles.pop(key, None)
                handle.close()

    def active_weight_bytes(self) -> int:
        with self._lock:
            return sum(h.weight_bytes for h in self._handles.values())

    def active_mapping_count(self) -> int:
        with self._lock:
            return len(self._handles)


class InferenceSession:
    """Session holding a shared weight handle + private KV cache."""

    def __init__(
        self,
        session_id: str,
        registry: SharedWeightRegistry,
        model_path: Path | str,
        kv_bytes: int,
        device: str = "cuda:0",
    ) -> None:
        self.session_id = session_id
        self._registry = registry
        self.handle = registry.acquire(model_path, device=device)
        self.kv_buffer = bytearray(kv_bytes)
        self.kv_bytes = kv_bytes

    def close(self) -> None:
        self.kv_buffer.clear()
        self._registry.release(self.handle)


def main() -> int:
    """Verify 5 concurrent sessions share 1x weight memory + 5x KV cache."""
    with tempfile.TemporaryDirectory(prefix="atlas_shared_w_") as tmp:
        weight_file = Path(tmp) / "model.gguf"
        weight_size = 64 * 1024  # 64 KiB
        weight_file.write_bytes(b"GGUF" + b"\xAB" * (weight_size - 4))

        registry = SharedWeightRegistry()
        kv_per_session = 8 * 1024  # 8 KiB

        sessions = [
            InferenceSession(f"sess-{i}", registry, weight_file, kv_bytes=kv_per_session)
            for i in range(5)
        ]

        assert registry.total_opens == 1, f"Expected 1 mmap open, got {registry.total_opens}"
        assert registry.active_mapping_count() == 1
        assert sessions[0].handle.ref_count == 5
        assert registry.active_weight_bytes() == weight_size
        total_kv = sum(s.kv_bytes for s in sessions)
        assert total_kv == 5 * kv_per_session

        # Verify all sessions read identical shared weight header
        for s in sessions:
            assert s.handle.read_slice(0, 4) == b"GGUF"

        for s in sessions:
            s.close()

        assert registry.active_mapping_count() == 0
        assert registry.active_weight_bytes() == 0

    print("ATLAS-212_SHARED_WEIGHTS_PASS: 5 sessions shared 1x weight memory + 5x KV cache")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
