"""One encoder, one compute pass and one submission for ordered kernel stages."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from math import prod
from pathlib import Path
import sys
import threading
from typing import Any, Sequence

import numpy as np
import wgpu

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.wgpu_driver import WgpuComputeDriver

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Readback:
    buffer: Any
    dtype: Any
    shape: tuple[int, ...]


@dataclass(frozen=True)
class BatchResult:
    command_count: int
    outputs: tuple[np.ndarray, ...]
    synchronized: bool


@dataclass(frozen=True)
class _Command:
    pipeline: Any
    bindings: tuple[Any, ...]
    workgroups: tuple[int, int, int]


class CommandBatcher:
    """Ordered dependent dispatches; fusion here means one pass, not shader fusion."""

    def __init__(self, driver: WgpuComputeDriver) -> None:
        self.driver = driver
        self._commands: list[_Command] = []
        self._lock = threading.RLock()

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._commands)

    def add(
        self, source: str, bindings: Sequence[Any], workgroups: tuple[int, int, int],
        *, entry_point: str = "main",
    ) -> None:
        limit = self.driver.device.limits["max-compute-workgroups-per-dimension"]
        if len(workgroups) != 3 or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1 or n > limit for n in workgroups
        ):
            raise ValueError("workgroups must contain three positive integers within device limits")
        if not bindings:
            raise ValueError("provide at least one buffer binding")
        with self._lock:
            try:
                pipeline = self.driver.compile_compute(source, entry_point=entry_point)
            except (wgpu.GPUError, RuntimeError):
                LOGGER.exception("Batch kernel compilation failed: %s", entry_point)
                raise
            self._commands.append(_Command(pipeline, tuple(bindings), tuple(workgroups)))

    def clear(self) -> None:
        with self._lock:
            self._commands.clear()

    def submit(self, readbacks: Sequence[Readback] = ()) -> BatchResult:
        with self._lock:
            if not self._commands:
                raise ValueError("cannot submit an empty batch")
            for item in readbacks:
                dtype = np.dtype(item.dtype)
                if not item.shape or any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                                         for n in item.shape):
                    raise ValueError("readback shape must contain positive integers")
                required = prod(item.shape) * dtype.itemsize
                if dtype.hasobject or required != item.buffer.size:
                    raise ValueError("readback dtype and shape must match the complete buffer")
            count = len(self._commands)
            try:
                encoder = self.driver.device.create_command_encoder()
                compute = encoder.begin_compute_pass()
                try:
                    for command in self._commands:
                        group = self.driver.create_bind_group(command.pipeline, command.bindings)
                        compute.set_pipeline(command.pipeline)
                        compute.set_bind_group(0, group)
                        compute.dispatch_workgroups(*command.workgroups)
                finally:
                    compute.end()
                self.driver.device.queue.submit([encoder.finish()])
                self._commands.clear()
                outputs = tuple(self.driver.read_buffer(item.buffer, item.dtype, item.shape)
                                for item in readbacks)
            except (wgpu.GPUError, RuntimeError):
                LOGGER.exception("Compute batch execution failed on %s", self.driver.info.device)
                raise
            return BatchResult(count, outputs, bool(readbacks))


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_156_cmd_batcher.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_156_CMD_BATCHER_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
