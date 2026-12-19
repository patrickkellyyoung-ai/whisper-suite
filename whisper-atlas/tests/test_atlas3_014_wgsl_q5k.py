"""Tests for ATLAS3-014-R2: WGSL fused Q5_K x F32 matvec, verified on a real GPU.

- Random Q5_K blocks (any byte pattern is a valid block once d and dmin are finite)
  are multiplied on the GPU and compared against the CPU reference.
- A per-weight oracle, written from the ggml index mapping, must agree with
  dequant_block on every weight.
- A hand-checked all-ones block gives an exact known answer.
"""

import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import atlas.native.gguf.wgsl_q5k_matvec as K  # noqa: E402
from atlas.native.gguf.wgsl_q5k_matvec import (  # noqa: E402
    BLOCK_BYTES,
    ERR_SHAPE,
    QK_K,
    Q5KKernelError,
    dequant_block,
    launch_matvec,
    matvec_ref,
    wgsl_source,
)


def random_block(rng: random.Random) -> bytes:
    d = struct.unpack("<e", struct.pack("<e", rng.uniform(-1.5, 1.5)))[0]
    dmin = struct.unpack("<e", struct.pack("<e", rng.uniform(-1.5, 1.5)))[0]
    rest = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES - 4))
    return struct.pack("<ee", d, dmin) + rest


def random_matrix(rng, n_rows, n_cols):
    return b"".join(random_block(rng) for _ in range(n_rows * (n_cols // QK_K)))


def oracle_weight(block: bytes, i: int) -> float:
    """Weight i decoded from the ggml index mapping, one weight at a time."""
    d, dmin = struct.unpack("<ee", block[0:4])
    sc = block[4:16]
    qh = block[16:48]
    qs = block[48:176]
    group, within = divmod(i, 64)          # 4 groups of 64 weights
    high, l = divmod(within, 32)           # low nibbles first, then high nibbles
    sub = 2 * group + high                 # which of the 8 sub-blocks
    if sub < 4:
        s, m = sc[sub] & 63, sc[sub + 4] & 63
    else:
        s = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4)
        m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4)
    byte = qs[group * 32 + l]
    nib = (byte >> 4) if high else (byte & 0x0F)
    fifth = (qh[l] >> (2 * group + high)) & 1
    return d * s * (nib + 16 * fifth) - dmin * m


@pytest.mark.parametrize("seed", range(12))
def test_dequant_matches_per_weight_oracle(seed):
    rng = random.Random(seed)
    block = random_block(rng)
    out = dequant_block(block)
    for i in range(QK_K):
        assert out[i] == pytest.approx(oracle_weight(block, i), rel=1e-12, abs=1e-12), f"weight {i}"


def test_hand_checked_all_ones_block_dequantises_to_one():
    # d=1, dmin=0, every sub-scale 1, every nibble 1, no fifth bit: every weight is 1.
    scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    qs = bytes([0x11] * 128)
    block = struct.pack("<ee", 1.0, 0.0) + scales + bytes(32) + qs
    assert dequant_block(block) == [1.0] * QK_K


def test_fifth_bit_adds_sixteen():
    scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    qs = bytes(128)                  # nibbles 0
    qh = bytes([0xFF] * 32)          # every fifth bit set
    block = struct.pack("<ee", 1.0, 0.0) + scales + qh + qs
    assert dequant_block(block) == [16.0] * QK_K


def test_minimum_subtracts_dmin_times_m():
    scales = bytes([0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0])  # m = 2 for sub-blocks 0..3
    block = struct.pack("<ee", 0.0, 0.5) + scales + bytes(32) + bytes(128)
    out = dequant_block(block)
    assert out[0] == pytest.approx(-1.0)      # -(dmin * m) = -(0.5 * 2)


def test_wgsl_source_declares_entry_point_bindings_and_workgroup_size():
    src = wgsl_source()
    assert "@compute @workgroup_size(64)" in src
    assert "fn main(" in src
    for binding in ("@binding(0)", "@binding(1)", "@binding(2)", "@binding(3)"):
        assert binding in src
    assert "unpack2x16float" in src


def test_wgsl_is_pure_compute_no_llama_server():
    src = wgsl_source().lower()
    assert "llama" not in src


def test_matvec_ref_matches_dense_dot_product():
    rng = random.Random(3)
    n_rows, n_cols = 3, 512
    weights = random_matrix(rng, n_rows, n_cols)
    x = [rng.uniform(-1, 1) for _ in range(n_cols)]
    y = matvec_ref(weights, n_rows, n_cols, x)
    per_row = (n_cols // QK_K) * BLOCK_BYTES
    for r in range(n_rows):
        row = weights[r * per_row:(r + 1) * per_row]
        dense = []
        for b in range(n_cols // QK_K):
            dense.extend(dequant_block(row[b * BLOCK_BYTES:(b + 1) * BLOCK_BYTES]))
        assert y[r] == pytest.approx(sum(w * xi for w, xi in zip(dense, x)), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n_rows,n_cols", [(1, 256), (63, 256), (64, 512), (65, 256), (300, 768)])
def test_gpu_kernel_matches_cpu_reference(n_rows, n_cols):
    rng = random.Random(n_rows * 1000 + n_cols)
    weights = random_matrix(rng, n_rows, n_cols)
    x = [rng.uniform(-1, 1) for _ in range(n_cols)]
    expected = matvec_ref(weights, n_rows, n_cols, x)
    got = launch_matvec(weights, n_rows, n_cols, x)
    assert len(got) == n_rows
    for g, e in zip(got, expected):
        assert g == pytest.approx(e, rel=1e-3, abs=1e-3)


def test_gpu_all_ones_block_gives_sum_of_inputs():
    scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    block = struct.pack("<ee", 1.0, 0.0) + scales + bytes(32) + bytes([0x11] * 128)
    x = [float(i % 7) - 3.0 for i in range(QK_K)]
    got = launch_matvec(block, 1, QK_K, x)
    assert got[0] == pytest.approx(sum(x), abs=1e-3)


def test_gpu_rows_are_independent():
    rng = random.Random(99)
    n_cols = 256
    weights = random_matrix(rng, 2, n_cols)
    x = [1.0] * n_cols
    full = launch_matvec(weights, 2, n_cols, x)
    row1 = launch_matvec(weights[BLOCK_BYTES:], 1, n_cols, x)
    assert full[1] == pytest.approx(row1[0], rel=1e-5, abs=1e-5)


def test_bad_shapes_are_refused_before_any_gpu_work():
    with pytest.raises(Q5KKernelError) as e:
        launch_matvec(b"", 1, 255, [0.0] * 255)
    assert e.value.code == ERR_SHAPE
    with pytest.raises(Q5KKernelError) as e:
        matvec_ref(bytes(BLOCK_BYTES), 1, 256, [0.0] * 10)
    assert e.value.code == ERR_SHAPE
    with pytest.raises(Q5KKernelError) as e:
        matvec_ref(bytes(BLOCK_BYTES + 1), 1, 256, [0.0] * 256)
    assert e.value.code == ERR_SHAPE


def test_missing_adapter_is_a_clear_error(monkeypatch):
    import wgpu
    monkeypatch.setattr(wgpu.gpu, "request_adapter_sync", lambda **kw: None)
    with pytest.raises(Q5KKernelError) as e:
        launch_matvec(bytes(BLOCK_BYTES), 1, QK_K, [0.0] * QK_K)
    assert e.value.code == K.ERR_NO_ADAPTER
