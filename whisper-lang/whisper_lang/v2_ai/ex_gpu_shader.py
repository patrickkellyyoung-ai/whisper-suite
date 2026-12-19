"""Live Whisper RMS normalization followed by a WebGPU matrix-vector product."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.v2_ai.wgsl_codegen import compile_shader, extract_shader

if TYPE_CHECKING:
    from wgpu import GPUDevice

_SHADER = Path(__file__).with_name("rmsnorm_matvec.wh")
_WORKGROUP_SIZE = 64


def rmsnorm_matvec(
    device: GPUDevice, vector: np.ndarray, gain: np.ndarray,
    weights: np.ndarray, *, epsilon: float = 1e-5,
) -> np.ndarray:
    """Return one output per matrix row, using float32 shader arithmetic."""
    import wgpu

    x, g, w = (np.asarray(value, dtype="<f4") for value in (vector, gain, weights))
    if x.ndim != 1 or not x.size or g.shape != x.shape or w.ndim != 2 or not w.shape[0] or w.shape[1] != x.size:
        raise ValueError("Expected vector and gain of length N and nonempty M-by-N weights")
    if not all(np.isfinite(value).all() for value in (x, g, w)):
        raise ValueError("Vector, gain, and weights must contain finite values")
    if not np.finfo(np.float32).tiny <= epsilon <= np.finfo(np.float32).max:
        raise ValueError("epsilon must be a positive normal float32 value")

    program = extract_shader(_SHADER.read_text(encoding="utf-8"))
    executable = compile_shader(device, program, entry_point="rmsnorm_matvec")
    inputs = [
        device.create_buffer_with_data(data=value.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        for value in (x, g, w)
    ]
    output = device.create_buffer(size=4 * w.shape[0], usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    parameter = device.create_buffer_with_data(
        data=np.asarray(epsilon, dtype="<f4").tobytes(), usage=wgpu.BufferUsage.UNIFORM,
    )
    bindings = [{"binding": index, "resource": {"buffer": buffer}}
                for index, buffer in enumerate([*inputs, output, parameter])]
    groups = (w.shape[0] + _WORKGROUP_SIZE - 1) // _WORKGROUP_SIZE
    executable.dispatch((groups, 1, 1), bindings={0: bindings})
    return np.frombuffer(device.queue.read_buffer(output), dtype="<f4").copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run a small example and print its result")
    if parser.parse_args().demo:
        import wgpu

        device = wgpu.gpu.request_adapter_sync().request_device_sync()
        print(rmsnorm_matvec(device, np.array([3, 4]), np.ones(2), np.eye(2)))
        return 0

    import pytest

    tests = Path(__file__).with_name("test_whisp2_022_gpu_shader.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-022-R2 RMSNORM MATVEC PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
