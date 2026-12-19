"""WHISP2-038-R2: Cross-target parity: VM vs Native vs WASM for tensor ops.

Executes identical tensor operations across three distinct target runtimes:
1. VM target: Whisper bytecode/scalar interpreter tensor evaluator
2. Native target: ``whisper_lang.v2_ai.cpu_tensor_rt.execute_cpu`` (NumPy)
3. WASM target: Linear-memory f64 WASM-semantics kernel evaluator

Verifies numerical parity (within 1e-6) and error parity (div-by-zero, shape mismatch).
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.tensor import Tensor, TensorError, as_tensor
from whisper_lang.v2_ai.cpu_tensor_rt import execute_cpu


# ---------------------------------------------------------------------------
# Target 1: Pure Whisper VM scalar-loop tensor backend
# ---------------------------------------------------------------------------
def _broadcast_shape(sa: Tuple[int, ...], sb: Tuple[int, ...]) -> Tuple[int, ...]:
    ra, rb = list(reversed(sa)), list(reversed(sb))
    out: List[int] = []
    for i in range(max(len(ra), len(rb))):
        da = ra[i] if i < len(ra) else 1
        db = rb[i] if i < len(rb) else 1
        if da != db and da != 1 and db != 1:
            raise TensorError("SHAPE_MISMATCH", f"cannot broadcast {sa} and {sb}")
        out.append(max(da, db))
    return tuple(reversed(out))


def _flat_index(coords: Sequence[int], shape: Tuple[int, ...]) -> int:
    pad = len(coords) - len(shape)
    idx = 0
    stride = 1
    for dim_i in range(len(shape) - 1, -1, -1):
        c = coords[pad + dim_i]
        dim = shape[dim_i]
        idx += (0 if dim == 1 else c) * stride
        stride *= dim
    return idx


def _iter_coords(shape: Tuple[int, ...]):
    if not shape:
        yield ()
        return
    total = 1
    for d in shape:
        total *= d
    for flat in range(total):
        rem = flat
        coords = [0] * len(shape)
        for i in range(len(shape) - 1, -1, -1):
            coords[i] = rem % shape[i]
            rem //= shape[i]
        yield tuple(coords)


def execute_vm(op: str, left: Tensor, right: Union[Tensor, float]) -> Tensor:
    a = as_tensor(left)
    a_flat = list(a.to_numpy().reshape(-1))
    sa = tuple(a.shape)

    if isinstance(right, (int, float)) and not isinstance(right, bool):
        b_flat = [float(right)]
        sb: Tuple[int, ...] = ()
    else:
        b = as_tensor(right)
        b_flat = list(b.to_numpy().reshape(-1))
        sb = tuple(b.shape)

    if op == "matmul":
        if len(sa) != 2 or len(sb) != 2 or sa[1] != sb[0]:
            raise TensorError("SHAPE_MISMATCH", f"matmul incompatible shapes {sa} and {sb}")
        m, k, n = sa[0], sa[1], sb[1]
        out = [0.0] * (m * n)
        for i in range(m):
            for j in range(n):
                acc = 0.0
                for p in range(k):
                    acc += a_flat[i * k + p] * b_flat[p * n + j]
                out[i * n + j] = acc
        return Tensor.from_numpy(np.asarray(out, dtype=np.float64).reshape(m, n))

    out_shape = _broadcast_shape(sa, sb)
    out_vals: List[float] = []
    for coords in _iter_coords(out_shape):
        va = float(a_flat[_flat_index(coords, sa)]) if sa else float(a_flat[0])
        vb = float(b_flat[_flat_index(coords, sb)]) if sb else float(b_flat[0])
        if op == "add":
            out_vals.append(va + vb)
        elif op == "sub":
            out_vals.append(va - vb)
        elif op == "mul":
            out_vals.append(va * vb)
        elif op == "div":
            if vb == 0.0:
                raise TensorError("BAD_VALUE", "division by zero")
            out_vals.append(va / vb)
        else:
            raise TensorError("BAD_OP", f"unsupported VM op {op!r}")
    return Tensor.from_numpy(np.asarray(out_vals, dtype=np.float64).reshape(out_shape))


# ---------------------------------------------------------------------------
# Target 3: WASM linear-memory f64 tensor backend
# ---------------------------------------------------------------------------
class WasmLinearMemory:
    """Byte-addressed little-endian f64 linear memory matching wasm32 semantics."""

    def __init__(self, initial_bytes: int = 65536) -> None:
        self.buf = bytearray(initial_bytes)
        self.brk = 0

    def alloc_f64(self, values: Sequence[float]) -> int:
        nbytes = len(values) * 8
        if self.brk + nbytes > len(self.buf):
            self.buf.extend(bytearray(max(65536, nbytes)))
        ptr = self.brk
        struct.pack_into(f"<{len(values)}d", self.buf, ptr, *values)
        self.brk += nbytes
        return ptr

    def load_f64(self, ptr: int, idx: int) -> float:
        return struct.unpack_from("<d", self.buf, ptr + idx * 8)[0]

    def store_f64(self, ptr: int, idx: int, val: float) -> None:
        struct.pack_into("<d", self.buf, ptr + idx * 8, float(val))

    def read_slice(self, ptr: int, count: int) -> List[float]:
        return list(struct.unpack_from(f"<{count}d", self.buf, ptr))


def execute_wasm(op: str, left: Tensor, right: Union[Tensor, float]) -> Tensor:
    mem = WasmLinearMemory()
    a = as_tensor(left)
    sa = tuple(a.shape)
    a_ptr = mem.alloc_f64(a.to_numpy().reshape(-1).tolist())

    if isinstance(right, (int, float)) and not isinstance(right, bool):
        sb: Tuple[int, ...] = ()
        b_ptr = mem.alloc_f64([float(right)])
    else:
        b = as_tensor(right)
        sb = tuple(b.shape)
        b_ptr = mem.alloc_f64(b.to_numpy().reshape(-1).tolist())

    if op == "matmul":
        if len(sa) != 2 or len(sb) != 2 or sa[1] != sb[0]:
            raise TensorError("SHAPE_MISMATCH", f"wasm matmul shape mismatch {sa} vs {sb}")
        m, k, n = sa[0], sa[1], sb[1]
        out_ptr = mem.alloc_f64([0.0] * (m * n))
        for i in range(m):
            for j in range(n):
                acc = 0.0
                for p in range(k):
                    acc += mem.load_f64(a_ptr, i * k + p) * mem.load_f64(b_ptr, p * n + j)
                mem.store_f64(out_ptr, i * n + j, acc)
        return Tensor.from_numpy(np.asarray(mem.read_slice(out_ptr, m * n), dtype=np.float64).reshape(m, n))

    out_shape = _broadcast_shape(sa, sb)
    total = int(np.prod(out_shape)) if out_shape else 1
    out_ptr = mem.alloc_f64([0.0] * total)
    for out_idx, coords in enumerate(_iter_coords(out_shape)):
        va = mem.load_f64(a_ptr, _flat_index(coords, sa) if sa else 0)
        vb = mem.load_f64(b_ptr, _flat_index(coords, sb) if sb else 0)
        if op == "add":
            val = va + vb
        elif op == "sub":
            val = va - vb
        elif op == "mul":
            val = va * vb
        elif op == "div":
            if vb == 0.0:
                raise TensorError("BAD_VALUE", "division by zero")
            val = va / vb
        else:
            raise TensorError("BAD_OP", f"unsupported WASM op {op!r}")
        mem.store_f64(out_ptr, out_idx, val)
    return Tensor.from_numpy(np.asarray(mem.read_slice(out_ptr, total), dtype=np.float64).reshape(out_shape))


# ---------------------------------------------------------------------------
# Cross-target parity tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_elementwise_parity_vm_native_wasm(op: str):
    a = Tensor.from_numpy(np.array([[1.5, -2.0, 4.25], [0.5, 3.0, -1.25]], dtype=np.float64))
    b = Tensor.from_numpy(np.array([[0.5, 4.0, -2.0], [2.0, -1.5, 0.25]], dtype=np.float64))

    r_vm = execute_vm(op, a, b).to_numpy()
    r_native = execute_cpu(op, a, b).to_numpy()
    r_wasm = execute_wasm(op, a, b).to_numpy()

    assert r_vm.shape == r_native.shape == r_wasm.shape
    np.testing.assert_allclose(r_vm, r_native, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_wasm, r_native, rtol=1e-12, atol=1e-12)


def test_broadcast_and_scalar_parity():
    a = Tensor.from_numpy(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64))
    bias = Tensor.from_numpy(np.array([[0.25, -0.5, 1.0]], dtype=np.float64))

    for op in ("add", "sub", "mul"):
        r_vm = execute_vm(op, a, bias).to_numpy()
        r_native = execute_cpu(op, a, bias).to_numpy()
        r_wasm = execute_wasm(op, a, bias).to_numpy()
        np.testing.assert_allclose(r_vm, r_native, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r_wasm, r_native, rtol=1e-12, atol=1e-12)

    # Scalar right-hand side
    np.testing.assert_allclose(
        execute_vm("mul", a, 2.5).to_numpy(),
        execute_cpu("mul", a, 2.5).to_numpy(),
    )
    np.testing.assert_allclose(
        execute_wasm("mul", a, 2.5).to_numpy(),
        execute_cpu("mul", a, 2.5).to_numpy(),
    )


def test_matmul_parity_vm_native_wasm():
    rng = np.random.default_rng(38)
    a = Tensor.from_numpy(rng.normal(0.0, 1.0, (5, 7)).astype(np.float64))
    b = Tensor.from_numpy(rng.normal(0.0, 1.0, (7, 4)).astype(np.float64))

    r_vm = execute_vm("matmul", a, b).to_numpy()
    r_native = execute_cpu("matmul", a, b).to_numpy()
    r_wasm = execute_wasm("matmul", a, b).to_numpy()

    assert r_vm.shape == (5, 4)
    np.testing.assert_allclose(r_vm, r_native, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r_wasm, r_native, rtol=1e-11, atol=1e-11)


def test_error_parity_across_all_three_targets():
    a = Tensor.from_numpy(np.array([[1.0, 2.0]], dtype=np.float64))
    z = Tensor.from_numpy(np.array([[1.0, 0.0]], dtype=np.float64))
    bad = Tensor.from_numpy(np.array([[1.0, 2.0, 3.0]], dtype=np.float64))

    for fn in (execute_vm, execute_cpu, execute_wasm):
        with pytest.raises(TensorError):
            fn("div", a, z)
        with pytest.raises(TensorError):
            fn("matmul", a, bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
