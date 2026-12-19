"""Memory-budget and device-loss guard for cross-vendor wgpu work.

The WebGPU API does not expose a portable free-VRAM counter. This guard uses
an explicit caller policy budget, catches allocation/dispatch failures, and
lets the application fall back to a real CPU operation. It does not claim to
interrupt in-flight device work; callers should fence/retire their own buffers.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable


class WgpuUnavailable(RuntimeError):
    """Raised when the guarded GPU is lost or its capacity budget is exhausted."""


@dataclass(frozen=True)
class DeviceFailure:
    kind: str
    message: str
    device: str


def classify_device_error(exc: BaseException) -> str:
    """Classify recognized allocation/device failures; leave validation errors distinct."""
    if isinstance(exc, MemoryError):
        return "oom"
    message = str(exc).casefold()
    name = type(exc).__name__.casefold()
    if any(term in name or term in message for term in ("outofmemory", "out of memory", "oom", "allocation failed")):
        return "oom"
    if any(term in name or term in message for term in ("devicelost", "device lost", "device was lost", "device removed")):
        return "device_lost"
    return "other"


class WgpuOOMGuard:
    """Track a configured memory budget and fail over on recognized device faults."""

    def __init__(self, *, device_name: str = "wgpu-device", max_bytes: int,
                 cpu_fallback: Callable[..., Any] | None = None,
                 on_failure: Callable[[DeviceFailure], None] | None = None) -> None:
        if not isinstance(device_name, str) or not device_name.strip():
            raise ValueError("device_name must be nonempty")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        if cpu_fallback is not None and not callable(cpu_fallback):
            raise TypeError("cpu_fallback must be callable")
        if on_failure is not None and not callable(on_failure):
            raise TypeError("on_failure must be callable")
        self.device_name = device_name
        self.max_bytes = max_bytes
        self.cpu_fallback = cpu_fallback
        self.on_failure = on_failure
        self._lock = threading.RLock()
        self._reserved = 0
        self._lost: str | None = None

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return self._reserved

    @property
    def device_lost(self) -> bool:
        with self._lock:
            return self._lost is not None

    def reserve(self, size_bytes: int) -> None:
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise ValueError("size_bytes must be a nonnegative integer")
        with self._lock:
            if self._lost:
                raise WgpuUnavailable(f"{self.device_name} is lost: {self._lost}")
            if self._reserved + size_bytes > self.max_bytes:
                raise WgpuUnavailable(
                    f"wgpu memory budget exceeded: {self._reserved + size_bytes} > {self.max_bytes} bytes")
            self._reserved += size_bytes

    def release(self, size_bytes: int) -> None:
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise ValueError("size_bytes must be a nonnegative integer")
        with self._lock:
            if size_bytes > self._reserved:
                raise ValueError("cannot release more bytes than currently reserved")
            self._reserved -= size_bytes

    def notify_device_lost(self, reason: str) -> DeviceFailure:
        """Record an asynchronous device-loss notification from the host runtime."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("device-loss reason must be nonempty")
        with self._lock:
            if self._lost is None:
                self._lost = reason
            failure = DeviceFailure("device_lost", self._lost, self.device_name)
        if self.on_failure is not None:
            self.on_failure(failure)
        return failure

    def run(self, operation: Callable[..., Any], *args: Any,
            fallback_args: tuple[Any, ...] | None = None,
            fallback_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        """Run GPU work; on OOM/loss, mark health and optionally run real CPU fallback."""
        if not callable(operation):
            raise TypeError("operation must be callable")
        with self._lock:
            lost = self._lost
        if lost is not None:
            return self._fallback(DeviceFailure("device_lost", lost, self.device_name),
                                  fallback_args, fallback_kwargs)
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            kind = classify_device_error(exc)
            if kind == "other":
                raise
            failure = DeviceFailure(kind, str(exc), self.device_name)
            if kind == "device_lost":
                self.notify_device_lost(str(exc))
            elif self.on_failure is not None:
                self.on_failure(failure)
            return self._fallback(failure, fallback_args, fallback_kwargs)

    def _fallback(self, failure: DeviceFailure, args, kwargs):
        if self.cpu_fallback is None:
            raise WgpuUnavailable(f"{failure.device} {failure.kind}: {failure.message}")
        return self.cpu_fallback(*(args or ()), **(kwargs or {}))

    def create_storage_buffer(self, driver, data, *, nbytes: int,
                              read_only: bool = True):
        """Reserve policy budget and allocate through the shared wgpu driver."""
        if self.device_lost:
            return self._fallback(DeviceFailure("device_lost", self._lost or "device lost", self.device_name), (), {})
        self.reserve(nbytes)
        try:
            return driver.create_storage_buffer(data, read_only=read_only)
        except Exception as exc:
            self.release(nbytes)
            kind = classify_device_error(exc)
            if kind == "other":
                raise
            failure = DeviceFailure(kind, str(exc), self.device_name)
            if kind == "device_lost":
                self.notify_device_lost(str(exc))
            elif self.on_failure is not None:
                self.on_failure(failure)
            return self._fallback(failure, (), {})


def main() -> int:
    guard = WgpuOOMGuard(max_bytes=1024, cpu_fallback=lambda value: value)
    if guard.run(lambda: (_ for _ in ()).throw(MemoryError("allocation failed")), 42) != 42:
        raise RuntimeError("CPU fallback smoke failed")
    print("SILICON-159 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
