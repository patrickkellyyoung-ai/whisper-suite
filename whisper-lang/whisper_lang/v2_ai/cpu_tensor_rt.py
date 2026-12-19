"""NumPy CPU dispatch for Whisper tensor IR operations."""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib.tensor import Tensor, TensorError, as_tensor

_ELEMENTWISE = {"add": "add", "sub": "subtract", "mul": "multiply", "div": "divide"}


def execute_cpu(op: str, left: Tensor, right: Tensor | float) -> Tensor:
    """Run one binary kernel on the existing float64 tensor representation.

    Elementwise operators use NumPy broadcasting. Matmul uses vector,
    matrix, and broadcast batch semantics. Input buffers are never modified.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise TensorError("BACKEND_UNAVAILABLE", "CPU tensor kernels require NumPy") from exc

    if op != "matmul" and op not in _ELEMENTWISE:
        raise TensorError("BAD_OP", f"unsupported CPU tensor operation {op!r}")
    a = as_tensor(left).to_numpy()
    if isinstance(right, (int, float)) and not isinstance(right, bool):
        b = np.asarray(right, dtype=np.float64)
    else:
        b = as_tensor(right).to_numpy()

    if op == "div" and np.any(b == 0):
        raise TensorError("BAD_VALUE", "division by zero")
    try:
        kernel = np.matmul if op == "matmul" else getattr(np, _ELEMENTWISE[op])
        output = np.asarray(kernel(a, b), dtype=np.float64)
    except ValueError as exc:
        raise TensorError("SHAPE_MISMATCH", f"{op} cannot combine {a.shape} and {b.shape}: {exc}") from exc
    if output.size == 0:
        return Tensor([], shape=output.shape)
    return Tensor.from_numpy(output)


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_021_cpu_tensor_rt.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-021-R2 CPU TENSOR RUNTIME PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
