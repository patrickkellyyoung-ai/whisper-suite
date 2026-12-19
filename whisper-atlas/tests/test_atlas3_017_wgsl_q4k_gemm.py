"""Tests for ATLAS3-017-R2: WGSL tiled Q4_K x F32 prefill GEMM shader & launcher."""

import random
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import atlas.native.gguf.wgsl_q4k_gemm as G  # noqa: E402
from atlas.native.gguf.wgsl_q4k_gemm import (  # noqa: E402
    BLOCK_BYTES,
    ERR_LAUNCH,
    ERR_NO_ADAPTER,
    ERR_SHAPE,
    Q4KGemmError,
    QK_K,
    dequant_block,
    dequant_matrix,
    dispatch_grid,
    launch_gemm,
    pack_params,
    pack_q4k_block,
    q4k_gemm_ref,
    wgsl_source,
)


def random_block(rng: random.Random) -> bytes:
    d = struct.unpack("<e", struct.pack("<e", rng.uniform(-1.5, 1.5)))[0]
    dmin = struct.unpack("<e", struct.pack("<e", rng.uniform(-1.5, 1.5)))[0]
    rest = bytes(rng.randrange(256) for _ in range(BLOCK_BYTES - 4))
    return struct.pack("<ee", d, dmin) + rest


def random_matrix(rng: random.Random, n_rows: int, n_cols: int) -> bytes:
    return b"".join(random_block(rng) for _ in range(n_rows * (n_cols // QK_K)))


def oracle_weight(block: bytes, i: int) -> float:
    """Decode weight i from the ggml layout independently of dequant_block."""
    d, dmin = struct.unpack("<ee", block[0:4])
    sc = block[4:16]
    qs = block[16:144]
    group, within = divmod(i, 64)          # 4 groups of 64 weights
    high, lane = divmod(within, 32)        # low nibble sub-block first
    sub = 2 * group + high
    if sub < 4:
        s, m = sc[sub] & 63, sc[sub + 4] & 63
    else:
        s = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4)
        m = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4)
    byte = qs[group * 32 + lane]
    nib = (byte >> 4) if high else (byte & 0x0F)
    return d * s * nib - dmin * m


ALL_ONES = struct.pack("<ee", 1.0, 0.0) + bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]) + bytes([0x11] * 128)


# ---- dequantisation ----------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_dequant_block_matches_per_weight_oracle(seed):
    rng = random.Random(seed)
    block = random_block(rng)
    out = dequant_block(block)
    assert len(out) == QK_K
    for i in range(QK_K):
        assert out[i] == pytest.approx(oracle_weight(block, i), rel=1e-6, abs=1e-6), f"weight {i}"


def test_all_ones_block_dequantises_to_one():
    assert dequant_block(ALL_ONES) == [1.0] * QK_K


def test_minimum_subtracts_dmin_times_m():
    scales = bytes([0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0])  # m = 2 for sub-blocks 0..3
    block = struct.pack("<ee", 0.0, 0.5) + scales + bytes(128)
    out = dequant_block(block)
    assert out[0] == pytest.approx(-1.0)
    assert out[127] == pytest.approx(-1.0)
    assert out[32] == pytest.approx(-1.0)


def test_high_nibble_decodes_odd_subblocks():
    scales = bytes([0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    # sub-block 1 is the high nibble of group 0 bytes; set all high nibbles to 5
    block = struct.pack("<ee", 1.0, 0.0) + scales + bytes([0x50] * 32) + bytes(96)
    out = dequant_block(block)
    assert out[32] == pytest.approx(5.0)
    assert out[0] == pytest.approx(0.0)  # low nibble is zero (sub-block 0 scale is 0 anyway)


def test_pack_helper_round_trips_random_draws():
    rng = random.Random(5)
    for _ in range(5):
        scales = [rng.randrange(64) for _ in range(8)]
        mins = [rng.randrange(64) for _ in range(8)]
        nibbles = [rng.randrange(16) for _ in range(256)]
        block = pack_q4k_block(0.25, 0.125, scales, mins, nibbles)
        assert len(block) == BLOCK_BYTES
        out = dequant_block(block)
        assert out[0] == pytest.approx(0.25 * scales[0] * nibbles[0] - 0.125 * mins[0])
        assert out[255] == pytest.approx(0.25 * scales[7] * nibbles[255] - 0.125 * mins[7])


def test_dequant_block_rejects_wrong_length():
    with pytest.raises(Q4KGemmError) as exc:
        dequant_block(b"\x00" * 143)
    assert exc.value.code == ERR_SHAPE


def test_dequant_matrix_decodes_rows_independently():
    raw = ALL_ONES + struct.pack("<ee", 2.0, 0.0) + bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]) + bytes([0x11] * 128)
    dense = dequant_matrix(raw, 2, 256)
    assert dense.shape == (2, 256)
    assert np.allclose(dense[0], 1.0)
    assert np.allclose(dense[1], 2.0)


# ---- WGSL shader source ------------------------------------------------------

def test_wgsl_declares_entry_point_and_workgroup_size():
    src = wgsl_source()
    assert "@compute @workgroup_size(8, 8, 1)" in src
    assert "fn main(" in src
    for binding in ("@binding(0)", "@binding(1)", "@binding(2)", "@binding(3)"):
        assert binding in src
    assert "unpack2x16float" in src
    assert "workgroupBarrier()" in src


def test_wgsl_uses_workgroup_tiles_and_bounds_checks():
    src = wgsl_source()
    assert "var<workgroup> xs: array<f32, 1024>;" in src
    assert "var<workgroup> ws: array<f32, 1024>;" in src
    assert "gm < p.M" in src
    assert "gn < p.N" in src
    assert "local_invocation_id" in src
    assert "local_invocation_index" in src
    assert "workgroup_id" in src
    assert "y[gm * p.N + gn] = acc[i][j];" in src


def test_wgsl_buffer_bindings_match_launcher_contract():
    src = wgsl_source()
    assert "@group(0) @binding(0) var<uniform> p: Params;" in src
    assert "@group(0) @binding(1) var<storage, read> x: array<f32>;" in src
    assert "@group(0) @binding(2) var<storage, read> w: array<u32>;" in src
    assert "@group(0) @binding(3) var<storage, read_write> y: array<f32>;" in src
    for field in ("M", "N", "K", "blocks_per_row", "k_tiles", "n_tiles", "m_tiles"):
        assert f"{field}: u32" in src


def test_wgsl_is_balanced_and_has_no_llama_references():
    src = wgsl_source()
    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")
    assert "llama" not in src.lower()
    assert "subprocess" not in src.lower()


def test_wgsl_k_tiles_line_up_with_q4k_subblocks():
    src = wgsl_source()
    assert "let k_blk = kt / 8u;" in src
    assert "let sub = kt % 8u;" in src
    assert "const WORDS_PER_BLOCK: u32 = 36u;" in src
    # the shader reads stages shared tiles before computing and re-syncs after
    assert src.count("workgroupBarrier();") == 2


# ---- dispatch / params -------------------------------------------------------

@pytest.mark.parametrize("M,N,expected", [
    (1, 1, (1, 1)),
    (32, 32, (1, 1)),
    (33, 32, (1, 2)),
    (32, 33, (2, 1)),
    (65, 33, (2, 3)),
    (256, 128, (4, 8)),
    (0, 50, (2, 0)),
])
def test_dispatch_grid_rounds_up_to_tile_multiples(M, N, expected):
    assert dispatch_grid(M, N) == expected


def test_dispatch_grid_rejects_bad_dimensions():
    with pytest.raises(Q4KGemmError) as exc:
        dispatch_grid(-1, 10)
    assert exc.value.code == ERR_SHAPE
    with pytest.raises(Q4KGemmError):
        dispatch_grid(10, 0)


def test_pack_params_layout_matches_uniform_struct():
    params = pack_params(M=65, N=33, K=512)
    assert len(params) == 32
    fields = struct.unpack("<8I", params)
    assert fields == (65, 33, 512, 2, 16, 2, 3, 0)


def test_pack_params_rejects_bad_dimensions():
    with pytest.raises(Q4KGemmError) as exc:
        pack_params(4, 8, 300)
    assert exc.value.code == ERR_SHAPE


# ---- reference GEMM -----------------------------------------------------------

def test_reference_gemm_matches_dense_numpy_product():
    rng = random.Random(11)
    M, N, K = 3, 5, 512
    weights = random_matrix(rng, N, K)
    x = np.array([[rng.uniform(-1, 1) for _ in range(K)] for _ in range(M)], dtype=np.float32)
    got = q4k_gemm_ref(x, weights, M, N, K)
    dense = np.array([dequant_block(weights[(r * 2 + b) * BLOCK_BYTES:(r * 2 + b + 1) * BLOCK_BYTES])
                      for r in range(N) for b in range(2)], dtype=np.float32).reshape(N, K)
    expected = x @ dense.T
    assert got.shape == (M, N)
    assert np.allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_reference_gemm_all_ones_weights_sums_rows():
    M, N, K = 2, 4, 256
    weights = ALL_ONES * N
    x = np.array([[float(i % 7) - 3.0 for i in range(K)] for _ in range(M)], dtype=np.float32)
    got = q4k_gemm_ref(x, weights, M, N, K)
    sums = x.sum(axis=1)
    for m in range(M):
        for n in range(N):
            assert got[m, n] == pytest.approx(float(sums[m]), abs=1e-3)


def test_reference_gemm_empty_batch_returns_empty():
    got = q4k_gemm_ref(np.empty((0, 256), dtype=np.float32), ALL_ONES, 0, 1, 256)
    assert got.shape == (0, 1)


def test_reference_gemm_ptoken_prefill_scale():
    # 70 tokens x 40 output rows across 3 tiles verifies row/col tiling math
    rng = random.Random(21)
    M, N, K = 70, 40, 512
    weights = random_matrix(rng, N, K)
    x = np.array([[rng.uniform(-0.5, 0.5) for _ in range(K)] for _ in range(M)], dtype=np.float32)
    got = q4k_gemm_ref(x, weights, M, N, K)
    # spot-check several (m, n) against explicit dot products
    dense = dequant_matrix(weights, N, K)
    for m in (0, 31, 32, 69):
        for n in (0, 31, 32, 39):
            assert got[m, n] == pytest.approx(float(np.dot(x[m], dense[n])), rel=1e-4, abs=1e-4)


# ---- shape validation ---------------------------------------------------------

def test_invalid_shapes_are_refused_before_gpu_work():
    with pytest.raises(Q4KGemmError) as exc:
        launch_gemm(np.zeros((1, 255), dtype=np.float32), b"", 1, 1, 255)
    assert exc.value.code == ERR_SHAPE
    with pytest.raises(Q4KGemmError) as exc:
        q4k_gemm_ref(np.zeros((1, 256), dtype=np.float32), bytes(BLOCK_BYTES + 1), 1, 1, 256)
    assert exc.value.code == ERR_SHAPE
    with pytest.raises(Q4KGemmError) as exc:
        q4k_gemm_ref(np.zeros((2, 256), dtype=np.float32), ALL_ONES, 1, 1, 256)
    assert exc.value.code == ERR_SHAPE
    with pytest.raises(Q4KGemmError) as exc:
        launch_gemm(np.zeros((1, 256), dtype=np.float32), ALL_ONES, 1, 0, 256)
    assert exc.value.code == ERR_SHAPE


# ---- launcher contract ---------------------------------------------------------

class FakeBackend:
    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result
        self.error = error

    def execute(self, shader, x, weights, params, output_len, dispatch):
        self.calls.append({
            "shader": shader, "x": x, "weights": weights,
            "params": params, "output_len": output_len, "dispatch": dispatch,
        })
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        # deterministic stand-in: output[m, n] = n + 0.01 * m
        M = struct.unpack("<8I", params)[0]
        N = struct.unpack("<8I", params)[1]
        return np.array([[n + 0.01 * m for n in range(N)] for m in range(M)], dtype=np.float32)


def test_launch_gemm_passes_shader_params_and_dispatch_to_backend():
    rng = random.Random(3)
    M, N, K = 35, 40, 512
    weights = random_matrix(rng, N, K)
    x = np.array([[rng.uniform(-1, 1) for _ in range(K)] for _ in range(M)], dtype=np.float32)
    backend = FakeBackend()
    out = launch_gemm(x, weights, M, N, K, backend=backend)
    assert out.shape == (M, N)
    assert np.allclose(out[0], np.arange(N, dtype=np.float32)) or out[0, 1] == pytest.approx(0.01 + 1.0)
    assert len(backend.calls) == 1
    call = backend.calls[0]
    assert call["shader"] == wgsl_source()
    assert call["weights"] == weights
    assert call["params"] == pack_params(M, N, K)
    assert call["output_len"] == M * N
    assert call["dispatch"] == dispatch_grid(M, N) == (2, 2)
    assert call["x"].dtype == np.float32 and call["x"].shape == (M, K)


def test_launch_gemm_backend_result_is_reshaped():
    backend = FakeBackend(result=np.arange(6, dtype=np.float32))
    out = launch_gemm(np.ones((2, 256), dtype=np.float32), ALL_ONES * 3, 2, 3, 256, backend=backend)
    assert out.shape == (2, 3)
    assert np.array_equal(out, np.arange(6, dtype=np.float32).reshape(2, 3))


def test_launch_gemm_empty_batch_skips_backend():
    class Exploding:
        def execute(self, *a, **k):
            raise AssertionError("backend must not be called for M=0")

    out = launch_gemm(np.empty((0, 256), dtype=np.float32), ALL_ONES, 0, 1, 256, backend=Exploding())
    assert out.shape == (0, 1)


def test_launch_gemm_rejects_wrong_result_size():
    backend = FakeBackend(result=np.zeros(5, dtype=np.float32))
    with pytest.raises(Q4KGemmError) as exc:
        launch_gemm(np.ones((1, 256), dtype=np.float32), ALL_ONES * 2, 1, 2, 256, backend=backend)
    assert exc.value.code == ERR_LAUNCH


def test_launch_gemm_wraps_backend_failures():
    backend = FakeBackend(error=RuntimeError("device lost"))
    with pytest.raises(Q4KGemmError) as exc:
        launch_gemm(np.ones((1, 256), dtype=np.float32), ALL_ONES, 1, 1, 256, backend=backend)
    assert exc.value.code == ERR_LAUNCH
    assert "device lost" in exc.value.message


def test_missing_adapter_raises_clear_error(monkeypatch):
    fake_wgpu = types.SimpleNamespace(
        gpu=types.SimpleNamespace(request_adapter_sync=lambda **kw: None),
    )
    monkeypatch.setitem(sys.modules, "wgpu", fake_wgpu)
    with pytest.raises(Q4KGemmError) as exc:
        launch_gemm(np.ones((1, 256), dtype=np.float32), ALL_ONES, 1, 1, 256)
    assert exc.value.code == ERR_NO_ADAPTER


# ---- tiling simulation ---------------------------------------------------------

def simulate_tiled(x, weights, M, N, K):
    """CPU mirror of the WGSL tile walk: 32x32 output tiles, BK=32 sub-block steps."""
    out = np.zeros((M, N), dtype=np.float32)
    blocks_per_row = K // QK_K
    n_tiles, m_tiles = dispatch_grid(M, N)
    for tile_n in range(n_tiles):
        for tile_m in range(m_tiles):
            # per-thread 4x4 register tiles, accumulated across all K steps
            acc = np.zeros((8, 8, 4, 4), dtype=np.float32)
            for kt in range(K // 32):
                k0 = kt * 32
                k_blk = kt // 8
                sub = kt % 8
                # X shared tile
                xs = np.zeros((32, 32), dtype=np.float32)
                for r in range(32):
                    gm = tile_m * 32 + r
                    if gm < M:
                        xs[r] = x[gm, k0:k0 + 32]
                # W shared tile, dequantised per (row, sub-block)
                ws = np.zeros((32, 32), dtype=np.float32)
                for r in range(32):
                    gn = tile_n * 32 + r
                    if gn < N:
                        blk = gn * blocks_per_row + k_blk
                        block = weights[blk * BLOCK_BYTES:(blk + 1) * BLOCK_BYTES]
                        ws[r] = dequant_block(block)[sub * 32:(sub + 1) * 32]
                for tx in range(8):
                    for ty in range(8):
                        for kk in range(32):
                            a = xs[ty * 4:ty * 4 + 4, kk]
                            b = ws[tx * 4:tx * 4 + 4, kk]
                            acc[ty, tx] += np.outer(a, b)
            for tx in range(8):
                for ty in range(8):
                    for i in range(4):
                        for j in range(4):
                            gm = tile_m * 32 + ty * 4 + i
                            gn = tile_n * 32 + tx * 4 + j
                            if gm < M and gn < N:
                                out[gm, gn] = acc[ty, tx, i, j]
    return out


def test_tiled_simulation_matches_reference_on_non_multiple_tiles():
    rng = random.Random(17)
    M, N, K = 65, 33, 512
    weights = random_matrix(rng, N, K)
    x = np.array([[rng.uniform(-1, 1) for _ in range(K)] for _ in range(M)], dtype=np.float32)
    ref = q4k_gemm_ref(x, weights, M, N, K)
    sim = simulate_tiled(x, weights, M, N, K)
    # float32 accumulation order differs between BLAS and the tiled loop
    assert np.allclose(sim, ref, rtol=1e-3, atol=1e-2)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-017-R2 PASS")
    raise SystemExit(code)
