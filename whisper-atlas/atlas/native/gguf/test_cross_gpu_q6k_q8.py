"""Cross-GPU numerical parity for Q6_K and Q8_0 matvec (ATLAS3-036).

Three parity checks, each comparing a GPU result against a host oracle:

* Q8_0: the fused WGSL kernel in ``wgsl_q8_0_matvec`` against its numpy oracle.
* Q6_K: a Q6_K codec (llama.cpp block layout, 210 bytes per 256 weights) is
  dequantised on the host, then the matrix-vector product runs on the GPU with
  a plain f32 WGSL kernel and is compared with numpy.
* Q6_K codec: encode/decode round trip within the quantisation bound, and a
  decoder check against an element-by-element transcription of the reference
  index mapping.

GPU tests skip only when no wgpu adapter exists. The host-side parity tests
always run.
"""

import os
import struct
import sys

import numpy as np
import pytest

GGUF_DIR = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\gguf"
HERE = os.path.dirname(os.path.abspath(__file__))
for path in (HERE, GGUF_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import wgsl_q8_0_matvec as q8mv  # noqa: E402

QK_K = 256
Q6K_BYTES = 210
GROUP = 64


# ---------------------------------------------------------------- Q6_K codec

def q6k_encode(weights: np.ndarray) -> bytes:
    w = np.asarray(weights, dtype=np.float32).reshape(-1, QK_K)
    out = bytearray()
    for block in w:
        sub = block.reshape(16, 16)
        amax_sub = np.abs(sub).max(axis=1)                  # per sub-block
        # Target amax/31 so the largest weight quantises to <= 31 (no clip), and keep
        # headroom below int8's 127 so fp16 rounding of d cannot overflow a multiplier.
        d_super = float(amax_sub.max()) / (126.0 * 31.0) if amax_sub.max() > 0 else 0.0
        d16 = np.float16(d_super)
        d = float(d16)
        if d > 0:
            sc = np.clip(np.round(amax_sub / (31.0 * d)), -128, 127).astype(np.int8)
        else:
            sc = np.zeros(16, dtype=np.int8)
        eff = d * sc.astype(np.float32)                     # effective sub-block scale
        q = np.zeros(QK_K, dtype=np.int32)
        for s in range(16):
            if eff[s] != 0.0:
                q[s * 16:(s + 1) * 16] = np.clip(np.round(sub[s] / eff[s]), -32, 31)
        u = (q + 32).astype(np.int32)                       # unsigned 0..63

        ql = np.zeros(128, dtype=np.uint8)
        qh = np.zeros(64, dtype=np.uint8)
        for n in range(2):
            base = n * 128
            for l in range(32):
                u1 = u[base + l]
                u2 = u[base + l + 32]
                u3 = u[base + l + 64]
                u4 = u[base + l + 96]
                ql[n * 64 + l] = (u1 & 0xF) | ((u3 & 0xF) << 4)
                ql[n * 64 + l + 32] = (u2 & 0xF) | ((u4 & 0xF) << 4)
                qh[n * 32 + l] = ((u1 >> 4) & 3) | (((u2 >> 4) & 3) << 2) \
                    | (((u3 >> 4) & 3) << 4) | (((u4 >> 4) & 3) << 6)
        out += ql.tobytes() + qh.tobytes() + sc.tobytes() + d16.tobytes()
    assert len(out) % Q6K_BYTES == 0
    return bytes(out)


def q6k_decode(raw: bytes) -> np.ndarray:
    """Reference decode, transcribed from the llama.cpp dequantize_row_q6_K index map."""
    if len(raw) % Q6K_BYTES:
        raise ValueError("Q6_K buffer length is not a multiple of 210")
    n_blocks = len(raw) // Q6K_BYTES
    y = np.zeros(n_blocks * QK_K, dtype=np.float32)
    for b in range(n_blocks):
        blk = raw[b * Q6K_BYTES:(b + 1) * Q6K_BYTES]
        ql = blk[0:128]
        qh = blk[128:192]
        sc = np.frombuffer(blk[192:208], dtype=np.int8)
        d = float(np.frombuffer(blk[208:210], dtype="<f2")[0])
        for n in range(2):
            ql_c = ql[n * 64:(n + 1) * 64]
            qh_c = qh[n * 32:(n + 1) * 32]
            sc_c = sc[n * 8:(n + 1) * 8]
            out = y[b * QK_K + n * 128: b * QK_K + (n + 1) * 128]
            for l in range(32):
                is_ = l // 16
                q1 = ((ql_c[l] & 0xF) | (((qh_c[l] >> 0) & 3) << 4)) - 32
                q2 = ((ql_c[l + 32] & 0xF) | (((qh_c[l] >> 2) & 3) << 4)) - 32
                q3 = ((ql_c[l] >> 4) | (((qh_c[l] >> 4) & 3) << 4)) - 32
                q4 = ((ql_c[l + 32] >> 4) | (((qh_c[l] >> 6) & 3) << 4)) - 32
                out[l] = d * sc_c[is_ + 0] * q1
                out[l + 32] = d * sc_c[is_ + 2] * q2
                out[l + 64] = d * sc_c[is_ + 4] * q3
                out[l + 96] = d * sc_c[is_ + 6] * q4
    return y


# ------------------------------------------------------ f32 matvec on the GPU

F32_MATVEC_WGSL = f"""
struct P {{
    rows: u32,
    cols: u32,
    _a: u32,
    _b: u32,
}};
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> part: array<f32, {GROUP}>;

@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let row = wg.x;
    let tid = lid.x;
    var acc: f32 = 0.0;
    if (row < p.rows) {{
        for (var c: u32 = tid; c < p.cols; c = c + {GROUP}u) {{
            acc = acc + w[row * p.cols + c] * x[c];
        }}
    }}
    part[tid] = acc;
    workgroupBarrier();
    var s: u32 = {GROUP // 2}u;
    loop {{
        if (s == 0u) {{ break; }}
        if (tid < s) {{ part[tid] = part[tid] + part[tid + s]; }}
        workgroupBarrier();
        s = s / 2u;
    }}
    if (tid == 0u && row < p.rows) {{ y[row] = part[0]; }}
}}
"""


def f32_matvec_gpu(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    import wgpu  # noqa: PLC0415
    rows, cols = w.shape
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync()
    st = wgpu.BufferUsage.STORAGE
    b_w = device.create_buffer_with_data(data=np.ascontiguousarray(w, np.float32).tobytes(), usage=st)
    b_x = device.create_buffer_with_data(data=np.ascontiguousarray(x, np.float32).tobytes(), usage=st)
    b_y = device.create_buffer(size=rows * 4, usage=st | wgpu.BufferUsage.COPY_SRC)
    b_p = device.create_buffer_with_data(
        data=np.array([rows, cols, 0, 0], np.uint32).tobytes(), usage=wgpu.BufferUsage.UNIFORM)
    module = device.create_shader_module(code=F32_MATVEC_WGSL)
    pipe = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
    bg = device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": b_w, "offset": 0, "size": b_w.size}},
        {"binding": 1, "resource": {"buffer": b_x, "offset": 0, "size": b_x.size}},
        {"binding": 2, "resource": {"buffer": b_y, "offset": 0, "size": b_y.size}},
        {"binding": 3, "resource": {"buffer": b_p, "offset": 0, "size": b_p.size}},
    ])
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(rows, 1, 1)
    cp.end()
    device.queue.submit([enc.finish()])
    return np.frombuffer(bytes(device.queue.read_buffer(b_y)), dtype=np.float32).copy()


def gpu_ok():
    try:
        import wgpu  # noqa: PLC0415
        return len(wgpu.gpu.enumerate_adapters_sync()) > 0
    except Exception:  # noqa: BLE001
        return False


needs_gpu = pytest.mark.skipif(not gpu_ok(), reason="no wgpu adapter available")


def q8_case(rows, cols, seed):
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.002, 0.05, rows * cols // 32).astype(np.float32)
    quants = rng.integers(-128, 128, (rows, cols)).astype(np.int8)
    x = rng.standard_normal(cols).astype(np.float32)
    return scales, quants, x


def parity_tolerance(dense, x):
    return 1e-5 * float(np.abs(dense).max() * np.abs(x).sum()) + 1e-6


# ------------------------------------------------------------ host-side tests

def test_q6k_block_size_is_210():
    assert len(q6k_encode(np.zeros(QK_K, np.float32))) == Q6K_BYTES


def test_q6k_zero_block_decodes_to_zero():
    assert np.all(q6k_decode(q6k_encode(np.zeros(QK_K, np.float32))) == 0.0)


def test_q6k_round_trip_within_quantisation_bound():
    rng = np.random.default_rng(21)
    w = rng.normal(0, 0.1, QK_K * 3).astype(np.float32)
    back = q6k_decode(q6k_encode(w))
    # Each sub-block's step is at most amax_sub/32; allow generous slack for fp16 scales.
    sub_amax = np.abs(w.reshape(-1, 16)).max(axis=1)
    bound = np.repeat(sub_amax / 32.0, 16) * 0.6 + 1e-4
    assert np.all(np.abs(back - w) <= bound)


def test_q6k_decode_matches_element_by_element_map():
    """Independent check: rebuild each element from its packed fields directly."""
    rng = np.random.default_rng(3)
    raw = q6k_encode(rng.normal(0, 0.2, QK_K).astype(np.float32))
    ql, qh = raw[0:128], raw[128:192]
    sc = np.frombuffer(raw[192:208], dtype=np.int8)
    d = float(np.frombuffer(raw[208:210], dtype="<f2")[0])
    expect = np.zeros(QK_K, dtype=np.float32)
    for e in range(QK_K):
        n, r = divmod(e, 128)
        quarter, l = divmod(r, 32)           # quarter 0..3 picks which of the four streams
        ql_byte = ql[n * 64 + (l if quarter in (0, 2) else l + 32)]
        nib = ql_byte & 0xF if quarter < 2 else ql_byte >> 4
        hi = (qh[n * 32 + l] >> (2 * quarter)) & 3
        q = (nib | (hi << 4)) - 32
        expect[e] = d * sc[e // 16] * q
    np.testing.assert_array_equal(q6k_decode(raw), expect)


def test_q6k_rejects_partial_block():
    with pytest.raises(ValueError, match="210"):
        q6k_decode(b"\x00" * 209)


def test_q8_host_oracle_matches_dense_product():
    scales, quants, x = q8_case(4, 64, seed=1)
    dense = (quants.reshape(4, 2, 32).astype(np.float32) * scales.reshape(4, 2)[:, :, None]).reshape(4, 64)
    np.testing.assert_allclose(q8mv.matvec_reference(scales, quants, x, 4, 64), dense @ x, rtol=1e-5)


def test_q6_host_matvec_matches_dense_product():
    rng = np.random.default_rng(8)
    w = rng.normal(0, 0.05, (4, QK_K)).astype(np.float32)
    raw = q6k_encode(w.reshape(-1))
    dense = q6k_decode(raw).reshape(4, QK_K)
    x = rng.standard_normal(QK_K).astype(np.float32)
    np.testing.assert_allclose(dense @ x, (dense.astype(np.float64) @ x.astype(np.float64)).astype(np.float32),
                               rtol=1e-5)


# ----------------------------------------------------------- GPU parity tests

@needs_gpu
def test_q8_gpu_matches_host_oracle():
    scales, quants, x = q8_case(8, 256, seed=2)
    gpu = q8mv.matvec_gpu(scales, quants, x, 8, 256)
    ref = q8mv.matvec_reference(scales, quants, x, 8, 256)
    dense = (quants.reshape(8, 8, 32).astype(np.float32) * scales.reshape(8, 8)[:, :, None]).reshape(8, 256)
    np.testing.assert_allclose(gpu, ref, atol=parity_tolerance(dense, x))


@needs_gpu
def test_q6k_gpu_matches_host_after_dequant():
    rng = np.random.default_rng(31)
    rows, cols = 6, QK_K * 2
    w = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
    dense = q6k_decode(q6k_encode(w.reshape(-1))).reshape(rows, cols)
    x = rng.standard_normal(cols).astype(np.float32)
    gpu = f32_matvec_gpu(dense, x)
    ref = dense.astype(np.float64) @ x.astype(np.float64)
    np.testing.assert_allclose(gpu, ref, atol=parity_tolerance(dense, x))


@needs_gpu
def test_q6k_gpu_wide_rows_exercise_group_stride():
    rng = np.random.default_rng(32)
    rows, cols = 3, QK_K * 4           # 1024 columns > 64 threads
    dense = q6k_decode(q6k_encode(rng.normal(0, 0.05, rows * cols).astype(np.float32))).reshape(rows, cols)
    x = rng.standard_normal(cols).astype(np.float32)
    gpu = f32_matvec_gpu(dense, x)
    np.testing.assert_allclose(gpu, dense.astype(np.float64) @ x.astype(np.float64),
                               atol=parity_tolerance(dense, x))


@needs_gpu
def test_q6k_and_q8_gpu_agree_on_shared_weights():
    """Same weight values stored as Q8_0 and as Q6_K should give nearly equal outputs."""
    rng = np.random.default_rng(40)
    rows, cols = 4, QK_K
    w = rng.normal(0, 0.05, (rows, cols)).astype(np.float32)
    x = rng.standard_normal(cols).astype(np.float32)
    q6_dense = q6k_decode(q6k_encode(w.reshape(-1))).reshape(rows, cols)
    q8_scales, q8_quants, _ = _q8_from_dense(w)
    gpu6 = f32_matvec_gpu(q6_dense, x)
    gpu8 = q8mv.matvec_gpu(q8_scales, q8_quants, x, rows, cols)
    np.testing.assert_allclose(gpu6, gpu8, atol=5e-3 * float(np.abs(w).max() * np.abs(x).sum()))


def _q8_from_dense(w):
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    amax = np.abs(blocks).max(axis=2)
    scales = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
    safe = np.where(scales > 0, scales, 1.0)
    quants = np.clip(np.round(blocks / safe[:, :, None]), -128, 127).astype(np.int8).reshape(rows, cols)
    return scales.reshape(-1), quants, None


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-036-R2 PASS")
    raise SystemExit(code)
