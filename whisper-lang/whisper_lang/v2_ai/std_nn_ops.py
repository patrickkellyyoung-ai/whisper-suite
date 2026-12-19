"""Whisper tensor neural primitives: dot, softmax, RMSNorm and interleaved RoPE."""
from __future__ import annotations

import math
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib.tensor import Tensor, TensorError, dot
from whisper_lang.stdlib.tensor_v2 import softmax


def rmsnorm(values: Tensor, weights: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Normalize each final-axis row, then apply one weight per feature."""
    if not values.shape or values.shape[-1] == 0 or weights.shape != values.shape[-1:]:
        raise TensorError("SHAPE_MISMATCH", "RMSNorm requires one weight per final-axis feature")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise TensorError("BAD_VALUE", "epsilon must be finite and positive")
    width = values.shape[-1]
    samples, gain = values.buffer(), weights.buffer()
    result = []
    root_epsilon = math.sqrt(epsilon)
    for offset in range(0, values.size, width):
        row = samples[offset : offset + width]
        scale = max(root_epsilon, max(map(abs, row)))
        normalized = [value / scale for value in row]
        rms = math.hypot(math.sqrt(math.fsum(v * v for v in normalized) / width), root_epsilon / scale)
        result.extend((v / rms) * gain[index] for index, v in enumerate(normalized))
    return Tensor(result, shape=values.shape)


def rope(values: Tensor, positions: Tensor, base: float = 10000.0) -> Tensor:
    """Rotate adjacent feature pairs for every sequence position, sharing positions across batches."""
    if values.ndim < 2 or not values.shape[-1] or values.shape[-1] % 2:
        raise TensorError("BAD_SHAPE", "RoPE expects [..., sequence, even positive width]")
    length, width = values.shape[-2:]
    if positions.shape != (length,):
        raise TensorError("SHAPE_MISMATCH", "RoPE requires one position per sequence row")
    if not math.isfinite(base) or base <= 1:
        raise TensorError("BAD_VALUE", "RoPE base must be finite and greater than one")
    position_values = positions.buffer()
    if not all(math.isfinite(pos) and pos >= 0 and pos.is_integer() for pos in position_values):
        raise TensorError("BAD_VALUE", "RoPE positions must be finite nonnegative integers")

    frequencies = [base ** (-feature / width) for feature in range(0, width, 2)]
    rotations = [
        [(math.cos(pos * freq), math.sin(pos * freq)) for freq in frequencies]
        for pos in position_values
    ]
    samples = values.buffer()
    result = []
    for row in range(values.size // width):
        for pair, (cosine, sine) in enumerate(rotations[row % length]):
            index = row * width + pair * 2
            x, y = samples[index], samples[index + 1]
            result.extend((x * cosine - y * sine, x * sine + y * cosine))
    return Tensor(result, shape=values.shape)


EXPORTS = {"dot": dot, "softmax": softmax, "rmsnorm": rmsnorm, "rope": rope}


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_018_nn_ops.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-018-R2 NEURAL OPS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
