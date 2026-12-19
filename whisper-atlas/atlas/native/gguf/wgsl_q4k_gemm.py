"""WGSL tiled Q4_K x F32 prefill GEMM compute shader & Python launcher (ATLAS3-017-R2).

Computes Y[M, N] = X[M, K] @ W[N, K]^T where:
  * X is row-major float32   (M tokens of the prefill batch, K = hidden dim),
  * W is row-major GGUF Q4_K  (N rows, K/256 super-blocks of 144 bytes each),
  * Y is row-major float32   (M x N).

Tile: 32 x 32 output elements per workgroup, 8 x 8 = 64 invocations, each
thread accumulating a 4 x 4 register tile. K is walked in BK=32 steps, which
lines up exactly with one Q4_K 32-weight sub-block, so every tile step reads a
single (block, sub-block) pair per W row. Both the X slice and the freshly
dequantised W slice are staged in 1024-float workgroup arrays before the
32-step dot-product loop.

The Q4_K decode in WGSL mirrors the ggml layout used by q4k_unpack.py:
  bytes  0..2  d (fp16)   bytes 2..4  dmin (fp16)   -> unpack2x16float(word0)
  bytes  4..16 packed 6-bit scales and mins (get_scale_min_k4)
  bytes 16..144 128 bytes of nibbles; group g byte i holds sub-block 2g
  (low nibble) and sub-block 2g+1 (high nibble) at lane i.
  weight = d * sc * q - dmin * min.

GPU access is lazy: importing this module needs only numpy. ``launch_gemm``
requests a wgpu adapter when no backend is injected and raises a clear
``Q4KGemmError(ERR_NO_ADAPTER)`` when no GPU is available. Tests can inject a
fake backend implementing ``execute(shader, x, weights, params, output_len,
dispatch) -> ndarray`` to verify the launcher contract without a GPU.
"""

from __future__ import annotations

import struct
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

QK_K = 256
BLOCK_BYTES = 144
WORDS_PER_BLOCK = BLOCK_BYTES // 4  # 36 u32 words, block-aligned
TILE = 32
THREAD_TILE = 4
WORKGROUP_SIZE = (8, 8, 1)
THREADS_PER_WORKGROUP = 64
SHARED_ELEMS = TILE * TILE  # 1024
SUBBLOCK_LANES = 32
SUBBLOCKS_PER_BLOCK = 8
PARAMS_U32_FIELDS = 8
PARAMS_BYTES = PARAMS_U32_FIELDS * 4

ERR_SHAPE = "shape"
ERR_NO_ADAPTER = "no_adapter"
ERR_LAUNCH = "launch"


class Q4KGemmError(Exception):
    """Domain error with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


WGSL_Q4K_GEMM = r"""
struct Params {
  M: u32,
  N: u32,
  K: u32,
  blocks_per_row: u32,
  k_tiles: u32,
  n_tiles: u32,
  m_tiles: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

const TILE: u32 = 32u;
const WORDS_PER_BLOCK: u32 = 36u;

var<workgroup> xs: array<f32, 1024>;
var<workgroup> ws: array<f32, 1024>;

fn scale_byte(base: u32, idx: u32) -> u32 {
  let word = base + 1u + (idx / 4u);
  let shift = (idx % 4u) * 8u;
  return (w[word] >> shift) & 0xFFu;
}

fn dequant_at(base: u32, sub: u32, lane: u32) -> f32 {
  let dm = unpack2x16float(w[base]);
  let d = dm.x;
  let dmin = dm.y;
  var sc: u32;
  var mn: u32;
  if (sub < 4u) {
    sc = scale_byte(base, sub) & 63u;
    mn = scale_byte(base, sub + 4u) & 63u;
  } else {
    sc = (scale_byte(base, sub + 4u) & 15u) | ((scale_byte(base, sub - 4u) >> 6u) << 4u);
    mn = (scale_byte(base, sub + 4u) >> 4u) | ((scale_byte(base, sub) >> 6u) << 4u);
  }
  let g = sub / 2u;
  let byte_pos = 16u + g * 32u + lane;
  let word = base + (byte_pos / 4u);
  let shift = (byte_pos % 4u) * 8u;
  let packed = (w[word] >> shift) & 0xFFu;
  var q: u32;
  if ((sub & 1u) == 0u) {
    q = packed & 0xFu;
  } else {
    q = (packed >> 4u) & 0xFu;
  }
  return d * f32(sc) * f32(q) - dmin * f32(mn);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32) {
  let tile_n = wg_id.x;
  let tile_m = wg_id.y;
  let tx = lid.x;
  let ty = lid.y;

  var acc: array<array<f32, 4>, 4>;
  for (var i = 0u; i < 4u; i = i + 1u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      acc[i][j] = 0.0;
    }
  }

  for (var kt = 0u; kt < p.k_tiles; kt = kt + 1u) {
    let k0 = kt * 32u;
    let k_blk = kt / 8u;
    let sub = kt % 8u;

    for (var idx = tid; idx < 1024u; idx = idx + 64u) {
      let r = idx / 32u;
      let c = idx % 32u;

      let gm = tile_m * 32u + r;
      var xv = 0.0;
      if (gm < p.M) {
        xv = x[gm * p.K + k0 + c];
      }
      xs[idx] = xv;

      let gn = tile_n * 32u + r;
      var wv = 0.0;
      if (gn < p.N) {
        let blk = gn * p.blocks_per_row + k_blk;
        wv = dequant_at(blk * WORDS_PER_BLOCK, sub, c);
      }
      ws[idx] = wv;
    }
    workgroupBarrier();

    for (var kk = 0u; kk < 32u; kk = kk + 1u) {
      var a: array<f32, 4>;
      var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i = i + 1u) {
        a[i] = xs[(ty * 4u + i) * 32u + kk];
        b[i] = ws[(tx * 4u + i) * 32u + kk];
      }
      for (var i = 0u; i < 4u; i = i + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
          acc[i][j] = acc[i][j] + a[i] * b[j];
        }
      }
    }
    workgroupBarrier();
  }

  let m_base = tile_m * 32u + ty * 4u;
  let n_base = tile_n * 32u + tx * 4u;
  for (var i = 0u; i < 4u; i = i + 1u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let gm = m_base + i;
      let gn = n_base + j;
      if (gm < p.M && gn < p.N) {
        y[gm * p.N + gn] = acc[i][j];
      }
    }
  }
}
""".strip()


def wgsl_source() -> str:
    """Return the WGSL compute shader source."""
    return WGSL_Q4K_GEMM


# ---- Q4_K reference decoding -------------------------------------------------

def _scale_min(scale_bytes: Sequence[int], sub: int) -> Tuple[int, int]:
    """Decode (scale, min) for sub-block ``sub`` (0..7) from 12 packed bytes."""
    if not 0 <= sub < SUBBLOCKS_PER_BLOCK:
        raise Q4KGemmError(ERR_SHAPE, "sub-block index must be in 0..7")
    if sub < 4:
        sc = int(scale_bytes[sub]) & 63
        mn = int(scale_bytes[sub + 4]) & 63
    else:
        sc = (int(scale_bytes[sub + 4]) & 0x0F) | ((int(scale_bytes[sub - 4]) >> 6) << 4)
        mn = (int(scale_bytes[sub + 4]) >> 4) | ((int(scale_bytes[sub]) >> 6) << 4)
    return sc, mn


def dequant_block(block: bytes) -> List[float]:
    """Decode one 144-byte Q4_K super-block into 256 float weights."""
    if len(block) != BLOCK_BYTES:
        raise Q4KGemmError(ERR_SHAPE, f"Q4_K block must be {BLOCK_BYTES} bytes, got {len(block)}")
    d, dmin = struct.unpack("<ee", block[0:4])
    scale_bytes = block[4:16]
    qs = block[16:144]
    out: List[float] = [0.0] * QK_K
    for sub in range(SUBBLOCKS_PER_BLOCK):
        sc, mn = _scale_min(scale_bytes, sub)
        g = sub // 2
        base = g * SUBBLOCK_LANES
        offset = sub * SUBBLOCK_LANES
        for lane in range(SUBBLOCK_LANES):
            byte = qs[base + lane]
            nib = (byte >> 4) if (sub & 1) else (byte & 0x0F)
            out[offset + lane] = d * sc * nib - dmin * mn
    return out


def dequant_matrix(weights: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    """Decode a row-major Q4_K weight matrix into an (n_rows, n_cols) array."""
    blocks_per_row = _validate_weight_shape(weights, n_rows, n_cols)
    dense = np.empty((n_rows, n_cols), dtype=np.float32)
    for row in range(n_rows):
        for b in range(blocks_per_row):
            start = (row * blocks_per_row + b) * BLOCK_BYTES
            dense[row, b * QK_K:(b + 1) * QK_K] = dequant_block(weights[start:start + BLOCK_BYTES])
    return dense


def pack_q4k_block(d: float, dmin: float, scales: Sequence[int], mins: Sequence[int],
                   nibbles: Sequence[int]) -> bytes:
    """Encode one Q4_K block (inverse of ``dequant_block``; used for fixtures)."""
    if len(scales) != SUBBLOCKS_PER_BLOCK or len(mins) != SUBBLOCKS_PER_BLOCK:
        raise Q4KGemmError(ERR_SHAPE, "scales and mins must have 8 entries")
    if len(nibbles) != QK_K:
        raise Q4KGemmError(ERR_SHAPE, "nibbles must have 256 entries")
    sc = [int(x) & 63 for x in scales]
    mn = [int(x) & 63 for x in mins]
    packed = [0] * 12
    for j in range(4):
        packed[j] = sc[j] | ((sc[j + 4] >> 4) << 6)
        packed[j + 4] = mn[j] | ((mn[j + 4] >> 4) << 6)
    for j in range(4, 8):
        packed[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4)
    qs = bytearray(128)
    nib = [int(x) & 0x0F for x in nibbles]
    for g in range(4):
        for i in range(SUBBLOCK_LANES):
            lo = nib[g * 64 + i]
            hi = nib[g * 64 + SUBBLOCK_LANES + i]
            qs[g * SUBBLOCK_LANES + i] = lo | (hi << 4)
    return struct.pack("<ee", d, dmin) + bytes(packed) + bytes(qs)


# ---- problem shaping / reference --------------------------------------------

def _validate_weight_shape(weights: bytes, n_rows: int, n_cols: int) -> int:
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 1:
        raise Q4KGemmError(ERR_SHAPE, "N must be a positive integer")
    if isinstance(n_cols, bool) or not isinstance(n_cols, int) or n_cols < 1:
        raise Q4KGemmError(ERR_SHAPE, "K must be a positive integer")
    if n_cols % QK_K != 0:
        raise Q4KGemmError(ERR_SHAPE, f"K must be a multiple of {QK_K}, got {n_cols}")
    if not isinstance(weights, (bytes, bytearray, memoryview)):
        raise Q4KGemmError(ERR_SHAPE, "weights must be bytes")
    blocks_per_row = n_cols // QK_K
    expected = n_rows * blocks_per_row * BLOCK_BYTES
    if len(weights) != expected:
        raise Q4KGemmError(ERR_SHAPE, f"weights length {len(weights)} != expected {expected}")
    return blocks_per_row


def _validate_x(x: Any, M: int, K: int) -> np.ndarray:
    try:
        arr = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise Q4KGemmError(ERR_SHAPE, f"X is not numeric: {exc}") from exc
    if M == 0:
        if arr.size != 0:
            raise Q4KGemmError(ERR_SHAPE, "M=0 requires an empty X")
        return arr.reshape(0, K)
    if arr.ndim != 2 or arr.shape != (M, K):
        raise Q4KGemmError(ERR_SHAPE, f"X shape {arr.shape} != ({M}, {K})")
    return np.ascontiguousarray(arr, dtype=np.float32)


def dispatch_grid(M: int, N: int) -> Tuple[int, int]:
    """Return (workgroups_x, workgroups_y) for an M x N output tile grid."""
    if M < 0 or N < 1:
        raise Q4KGemmError(ERR_SHAPE, "M must be >= 0 and N >= 1")
    n_tiles = -(-N // TILE)
    m_tiles = -(-M // TILE) if M else 0
    return n_tiles, m_tiles


def pack_params(M: int, N: int, K: int) -> bytes:
    """Pack the 32-byte uniform buffer consumed by the shader."""
    if M < 0 or N < 1 or K < 1 or K % QK_K != 0:
        raise Q4KGemmError(ERR_SHAPE, f"invalid GEMM dimensions M={M} N={N} K={K}")
    blocks_per_row = K // QK_K
    k_tiles = K // TILE
    n_tiles, m_tiles = dispatch_grid(M, N)
    return struct.pack(
        "<8I", M, N, K, blocks_per_row, k_tiles, n_tiles, m_tiles, 0,
    )


def q4k_gemm_ref(x: Any, weights: bytes, M: int, N: int, K: int) -> np.ndarray:
    """CPU reference: dequantise W, then compute X @ W^T in float32."""
    _validate_weight_shape(weights, N, K)
    xa = _validate_x(x, M, K)
    if M == 0:
        return np.empty((0, N), dtype=np.float32)
    dense = dequant_matrix(weights, N, K)
    return np.ascontiguousarray(xa @ dense.T, dtype=np.float32)


# ---- launching ---------------------------------------------------------------

class _WgpuBackend:
    """Thin wgpu-py executor for the Q4_K GEMM compute pipeline."""

    def __init__(self, wgpu_mod: Any, device: Any) -> None:
        self._wgpu = wgpu_mod
        self._device = device

    def execute(self, shader: str, x: np.ndarray, weights: bytes, params: bytes,
                output_len: int, dispatch: Tuple[int, int]) -> np.ndarray:
        wgpu = self._wgpu
        device = self._device
        usage = wgpu.BufferUsage
        module = device.create_shader_module(code=shader)
        pipeline = device.create_compute_pipeline(
            layout="auto",
            compute={"module": module, "entry_point": "main"},
        )
        buf_params = device.create_buffer_with_data(data=params, usage=usage.UNIFORM)
        buf_x = device.create_buffer_with_data(data=x.tobytes(), usage=usage.STORAGE)
        buf_w = device.create_buffer_with_data(data=bytes(weights), usage=usage.STORAGE)
        buf_y = device.create_buffer(
            size=max(1, output_len) * 4,
            usage=usage.STORAGE | usage.COPY_SRC,
        )
        bind_group = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": buf_params, "offset": 0, "size": len(params)}},
                {"binding": 1, "resource": {"buffer": buf_x, "offset": 0, "size": buf_x.size}},
                {"binding": 2, "resource": {"buffer": buf_w, "offset": 0, "size": buf_w.size}},
                {"binding": 3, "resource": {"buffer": buf_y, "offset": 0, "size": buf_y.size}},
            ],
        )
        encoder = device.create_command_encoder()
        pass_enc = encoder.begin_compute_pass()
        pass_enc.set_pipeline(pipeline)
        pass_enc.set_bind_group(0, bind_group)
        pass_enc.dispatch_workgroups(int(dispatch[0]), int(dispatch[1]), 1)
        pass_enc.end()
        raw = device.queue.read_buffer(buf_y)
        device.queue.submit([encoder.finish()])
        return np.frombuffer(raw, dtype=np.float32)[:output_len].copy()


def _default_backend() -> Any:
    try:
        import wgpu  # type: ignore
    except Exception as exc:  # noqa: BLE001 - any import failure means no GPU path
        raise Q4KGemmError(ERR_NO_ADAPTER, f"wgpu is not available: {exc}") from exc
    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception as exc:  # noqa: BLE001
        raise Q4KGemmError(ERR_NO_ADAPTER, f"adapter request failed: {exc}") from exc
    if adapter is None:
        raise Q4KGemmError(ERR_NO_ADAPTER, "no wgpu adapter available for Q4_K GEMM")
    device = adapter.request_device_sync()
    return _WgpuBackend(wgpu, device)


def launch_gemm(x: Any, weights: bytes, M: int, N: int, K: int,
                backend: Optional[Any] = None) -> np.ndarray:
    """Run the tiled WGSL Q4_K x F32 prefill GEMM and return an (M, N) array.

    ``backend`` may be injected (object with ``execute(...)``); when omitted a
    wgpu adapter is requested lazily.
    """
    blocks_per_row = _validate_weight_shape(weights, N, K)
    xa = _validate_x(x, M, K)
    if M == 0:
        return np.empty((0, N), dtype=np.float32)

    params = pack_params(M, N, K)
    dispatch = dispatch_grid(M, N)
    shader = wgsl_source()
    runner = backend if backend is not None else _default_backend()
    try:
        result = runner.execute(
            shader,
            np.ascontiguousarray(xa, dtype=np.float32),
            bytes(weights),
            params,
            M * N,
            dispatch,
        )
    except Q4KGemmError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise Q4KGemmError(ERR_LAUNCH, f"GEMM dispatch failed: {exc}") from exc

    arr = np.asarray(result, dtype=np.float32)
    if arr.size != M * N:
        raise Q4KGemmError(
            ERR_LAUNCH,
            f"backend returned {arr.size} values, expected {M * N}",
        )
    _ = blocks_per_row  # validated above; documents intent
    return arr.reshape(M, N)


def main() -> int:
    """Run the ATLAS3-017-R2 suite and print the pass token only on success."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    suite = root / "tests" / "test_atlas3_017_wgsl_q4k_gemm.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("ATLAS3_017_R2_WGSL_Q4K_GEMM_OK: tiled Q4_K GEMM shader & launcher verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
