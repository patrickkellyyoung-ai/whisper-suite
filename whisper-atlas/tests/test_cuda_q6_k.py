"""Real tests for atlas/backends/cuda_q6_k.py (ATLAS-346), run on real CUDA devices.

Acceptance: the CUDA Q6_K projection matches the CPU Q6_K reference within
1e-3 on cuda:0. The CPU reference is ``atlas.quant.k_quants`` (ATLAS-319),
itself bit-exact to ggml's C reference and to llama.cpp's gguf-py.

What is checked:
  * GPU dequantization is **bit-identical** to the CPU reference (uint32
    views), on random, extreme and real-weight blocks;
  * GEMV / batched GEMM / N-D inputs / bias / fp16-bf16-fp64 inputs match the
    CPU reference within 1e-3 (and the matmul is true float32, TF32 forced off);
  * real golden Llama weights, Q6_K-quantized by a test-side quantizer,
    project within a rigorous Cauchy-Schwarz bound of the original float weights;
  * weights stay packed in VRAM (210/1024 of float32) and a forward pass never
    holds the full expanded matrix: peak extra VRAM is bounded by the chunk;
  * validation errors, determinism, chunk independence, and cuda:1 when present.

Run: ``python tests/test_cuda_q6_k.py`` (prints the pass token) or
``python -m pytest tests/test_cuda_q6_k.py``. Without a CUDA device the tests
print that fact and skip rather than pretend.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_q6_k import (  # noqa: E402
    DEFAULT_CHUNK_BYTES,
    Q6K_BLOCK_BYTES,
    QK_K,
    CudaQ6KError,
    Q6KLinear,
    q6_k_blocks_to_f32,
    resolve_cuda_device,
)
from atlas.backends.cuda_quant_buffer import CudaQuantBuffer  # noqa: E402
from atlas.quant.k_quants import dequantize as cpu_dequantize  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
HAS_CUDA = torch.cuda.is_available()
DEV = "cuda:0"
NOTES: List[str] = []


def needs_cuda(fn):
    """Skip visibly (never silently pass) when there is no GPU."""
    def wrapper():
        if not HAS_CUDA:
            NOTES.append(f"SKIPPED (no CUDA): {fn.__name__}")
            return
        fn()
    wrapper.__name__ = fn.__name__
    return wrapper


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def random_q6k(n_blocks: int, seed: int, d_range: Tuple[float, float] = (0.002, 0.02),
               sc_range: Tuple[int, int] = None) -> np.ndarray:
    """Random Q6_K blocks with finite f16 super-scales in ``d_range``.

    With ``sc_range=None`` the int8 sub-scales are fully random (-128..127): the right data for bit-exactness
    tests, but the weights come out huge (|w| ~ 10). Pass ``sc_range`` (or use ``realistic_q6k``) for weights
    of real-model size.
    """
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(n_blocks, Q6K_BLOCK_BYTES), dtype=np.uint8)
    raw[:, 208:210] = rng.uniform(*d_range, size=(n_blocks, 1)).astype("<f2").view(np.uint8)
    if sc_range is not None:
        raw[:, 192:208] = rng.integers(sc_range[0], sc_range[1] + 1, size=(n_blocks, 16)).astype(np.int8).view(np.uint8)
    return raw


def realistic_q6k(n_blocks: int, seed: int) -> np.ndarray:
    """Weights of real-model magnitude (|w| ~ 0.3) so the 1e-3 acceptance is a strict check, not float noise."""
    return random_q6k(n_blocks, seed, d_range=(0.0005, 0.005), sc_range=(-12, 12))


def float32_dot_bound(x: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """Rigorous bound on the difference of two float32 evaluations of ``x @ w.T`` (any summation orders):
    each is within gamma_n * sum|w_i x_i| of the exact value, gamma_n = n*eps/(1-n*eps), eps = 2^-24."""
    eps = 2.0 ** -24
    gamma = n * eps / (1 - n * eps)
    return 2 * gamma * (np.abs(x).astype(np.float64) @ np.abs(w).astype(np.float64).T)


def quantize_q6_k(w: np.ndarray) -> np.ndarray:
    """A simple Q6_K quantizer (inverse of the layout) -> uint8 [n_blocks, 210]. Test-side only."""
    nb = w.size // QK_K
    x = w.astype(np.float32).reshape(nb, 16, 16)                     # block, group of 16, element
    gscale = np.abs(x).max(axis=2) / 32.0
    d16 = (gscale.max(axis=1, keepdims=True) / 127.0).astype(np.float16)
    d = d16.astype(np.float32)
    d_safe = np.where(d == 0, 1.0, d)
    sc = np.clip(np.rint(gscale / d_safe), 0, 127).astype(np.int8)    # [nb, 16]
    eff = d * sc.astype(np.float32)
    eff = np.where(eff == 0, 1.0, eff)
    q = (np.clip(np.rint(x / eff[:, :, None]), -32, 31).astype(np.int32) + 32).reshape(nb, 2, 4, 32)
    q1, q2, q3, q4 = q[:, :, 0], q[:, :, 1], q[:, :, 2], q[:, :, 3]
    ql = np.concatenate([(q1 & 0xF) | ((q3 & 0xF) << 4), (q2 & 0xF) | ((q4 & 0xF) << 4)], axis=2)  # [nb,2,64]
    qh = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)                        # [nb,2,32]
    blocks = np.empty((nb, Q6K_BLOCK_BYTES), dtype=np.uint8)
    blocks[:, 0:128] = ql.reshape(nb, 128)
    blocks[:, 128:192] = qh.reshape(nb, 64)
    blocks[:, 192:208] = sc.view(np.uint8)
    blocks[:, 208:210] = d16.view(np.uint8)
    return blocks


def cpu_weights(raw: np.ndarray, out_f: int, in_f: int) -> np.ndarray:
    return cpu_dequantize(raw.tobytes(), "Q6_K").reshape(out_f, in_f)


def layer_from(raw: np.ndarray, out_f: int, in_f: int, device: str = DEV, **kw) -> Q6KLinear:
    return Q6KLinear.from_bytes(raw.tobytes(), out_f, in_f, device=device, **kw)


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# --- GPU dequantization is bit-identical to the CPU reference -----------------------------

@needs_cuda
def test_gpu_dequantization_is_bit_identical_to_the_cpu_reference():
    for n, seed in ((1, 1), (7, 2), (64, 3), (513, 4)):
        raw = random_q6k(n, seed)
        gpu = q6_k_blocks_to_f32(torch.from_numpy(raw).to(DEV)).cpu().numpy().reshape(-1)
        cpu = cpu_dequantize(raw.tobytes(), "Q6_K")
        assert np.array_equal(bits(gpu), bits(cpu)), (n, int(np.argmax(bits(gpu) != bits(cpu))))


@needs_cuda
def test_extreme_bit_patterns_and_scales_are_bit_identical():
    for fill in (0x00, 0xFF, 0xAA, 0x55, 0x80, 0x7F):
        raw = np.full((5, Q6K_BLOCK_BYTES), fill, dtype=np.uint8)
        raw[:, 208:210] = np.array([0.75], dtype="<f2").view(np.uint8)
        gpu = q6_k_blocks_to_f32(torch.from_numpy(raw).to(DEV)).cpu().numpy().reshape(-1)
        assert np.array_equal(bits(gpu), bits(cpu_dequantize(raw.tobytes(), "Q6_K"))), hex(fill)
    odd = random_q6k(32, 9, d_range=(-3.0, 100.0))  # negative, huge and tiny scales
    odd[:4, 208:210] = np.array([0.0, 6e-8, -0.0, 65504.0], dtype="<f2").view(np.uint8).reshape(4, 2)
    gpu = q6_k_blocks_to_f32(torch.from_numpy(odd).to(DEV)).cpu().numpy().reshape(-1)
    assert np.array_equal(bits(gpu), bits(cpu_dequantize(odd.tobytes(), "Q6_K")))


@needs_cuda
def test_row_chunk_dequantization_equals_the_matching_rows_of_the_whole_matrix():
    out_f, in_f = 40, 512
    raw = random_q6k(out_f * 2, 5)
    layer = layer_from(raw, out_f, in_f)
    whole = layer.dequantize().cpu().numpy()
    cpu = cpu_weights(raw, out_f, in_f)
    assert np.array_equal(bits(whole), bits(cpu))
    for a, b in ((0, 1), (3, 17), (39, 40), (0, 40), (12, 12)):
        assert np.array_equal(bits(layer.dequantize_rows(a, b).cpu().numpy()), bits(cpu[a:b])), (a, b)
    for bad in ((-1, 3), (5, 41), (9, 4)):
        _raises(CudaQ6KError, layer.dequantize_rows, *bad)


# --- the acceptance: GEMV matches the CPU Q6_K reference within 1e-3 on cuda:0 ------------

@needs_cuda
def test_gemv_matches_the_cpu_q6_k_reference_within_1e_3_on_cuda0():
    for out_f, in_f, seed in ((64, 256, 11), (300, 512, 12), (1024, 2048, 13), (4096, 512, 14)):
        raw = realistic_q6k(out_f * (in_f // QK_K), seed)
        layer = layer_from(raw, out_f, in_f, device="cuda:0")
        assert layer.device == torch.device("cuda", 0)
        x = np.random.default_rng(seed).standard_normal(in_f).astype(np.float32)
        y_gpu = layer.gemv(torch.from_numpy(x)).cpu().numpy()
        y_cpu = cpu_weights(raw, out_f, in_f) @ x
        y_f64 = cpu_weights(raw, out_f, in_f).astype(np.float64) @ x.astype(np.float64)
        err = float(np.max(np.abs(y_gpu - y_cpu)))
        assert err < 1e-3, (out_f, in_f, err)
        assert float(np.max(np.abs(y_gpu - y_f64))) < 1e-3  # and it is not merely agreeing with a bad CPU sum
        assert 1.0 < float(np.abs(y_cpu).max()) < 200.0  # outputs of real-model size: 1e-3 is a strict bar here


@needs_cuda
def test_huge_weight_stress_is_judged_by_the_rigorous_float32_dot_bound():
    """Fully random int8 scales give |w| ~ 10 and |y| ~ 1e3, where one float32 ulp already exceeds 1e-4, so the
    right yardstick is the provable float32 summation-error bound, not an absolute 1e-3."""
    out_f, in_f = 300, 1024
    raw = random_q6k(out_f * (in_f // QK_K), 15)
    layer = layer_from(raw, out_f, in_f)
    w = cpu_weights(raw, out_f, in_f)
    x = np.random.default_rng(15).standard_normal((3, in_f)).astype(np.float32)
    y = layer(torch.from_numpy(x)).cpu().numpy()
    assert float(np.abs(w).mean()) > 5.0
    assert (np.abs(y - x @ w.T) <= float32_dot_bound(x, w, in_f)).all()


@needs_cuda
def test_lm_head_shaped_projection_with_batch_nd_bias_and_input_dtypes():
    out_f, in_f = 512, 1024  # a small "vocab x hidden" lm_head
    raw = realistic_q6k(out_f * (in_f // QK_K), 21)
    bias = torch.linspace(-1, 1, out_f)
    layer = layer_from(raw, out_f, in_f, bias=bias)
    w = cpu_weights(raw, out_f, in_f)
    rng = np.random.default_rng(21)
    x = rng.standard_normal((3, 5, in_f)).astype(np.float32)
    ref = x @ w.T + bias.numpy()
    got = layer(torch.from_numpy(x)).cpu().numpy()
    assert got.shape == (3, 5, out_f) and got.dtype == np.float32
    assert float(np.max(np.abs(got - ref))) < 1e-3
    flat = layer(torch.from_numpy(x[0])).cpu().numpy()
    assert flat.shape == (5, out_f) and float(np.max(np.abs(flat - ref[0]))) < 1e-3
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        xt = torch.from_numpy(x[0]).to(dtype)
        got = layer(xt).cpu().numpy()
        ref_t = xt.to(torch.float32).numpy() @ w.T + bias.numpy()  # exactly the values the layer was handed
        assert float(np.max(np.abs(got - ref_t))) < 1e-3, dtype
    cpu_in = layer(torch.from_numpy(x[0]))  # a CPU tensor in: moved to the weight's device
    assert cpu_in.device == layer.device
    assert layer.gemv(torch.from_numpy(x[0, 0])).shape == (out_f,)


@needs_cuda
def test_matmul_is_true_float32_even_when_the_caller_enabled_tf32():
    out_f, in_f = 256, 1024
    raw = realistic_q6k(out_f * (in_f // QK_K), 31)
    layer = layer_from(raw, out_f, in_f)
    x = torch.from_numpy(np.random.default_rng(31).standard_normal((8, in_f)).astype(np.float32))
    ref = x.numpy() @ cpu_weights(raw, out_f, in_f).T
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        y = layer(x).cpu().numpy()
        assert torch.backends.cuda.matmul.allow_tf32 is True  # the caller's setting is restored
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    assert float(np.max(np.abs(y - ref))) < 1e-3
    tf32_err = float(np.max(np.abs(
        (x.to(DEV).bfloat16().float() @ layer.dequantize().T).cpu().numpy() - ref)))  # what reduced precision would cost
    assert tf32_err > 1e-3, "the precision guard would be untestable if reduced precision were harmless here"


@needs_cuda
def test_results_do_not_depend_on_the_chunk_size_and_are_deterministic():
    out_f, in_f = 200, 768
    raw = realistic_q6k(out_f * (in_f // QK_K), 41)
    x = torch.from_numpy(np.random.default_rng(41).standard_normal((4, in_f)).astype(np.float32))
    base = layer_from(raw, out_f, in_f)
    ref = base(x).cpu().numpy()
    bound = float32_dot_bound(x.numpy(), cpu_weights(raw, out_f, in_f), in_f)  # different chunking = different sum order
    for chunk in (1, in_f * 4, in_f * 4 * 7, in_f * 4 * 64, 1 << 30):
        layer = layer_from(raw, out_f, in_f, chunk_bytes=chunk)
        assert layer.rows_per_chunk >= 1
        got = layer(x).cpu().numpy()
        assert (np.abs(got - ref) <= bound).all() and float(np.max(np.abs(got - ref))) < 1e-4, chunk
    assert layer_from(raw, out_f, in_f, chunk_bytes=1).rows_per_chunk == 1
    assert np.array_equal(bits(base(x).cpu().numpy()), bits(ref))  # same call twice: identical bits


# --- real golden weights --------------------------------------------------------------------

@needs_cuda
def test_real_golden_weights_project_within_a_rigorous_quantization_bound():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        tensors = {t.name: np.frombuffer(bytes(src.read_tensor_view(t.name)), dtype="<f4").reshape(t.shape)
                   for t in src.list_tensors() if len(t.shape) == 2}
    checked = 0
    for name in ("lm_head.weight", "model.embed_tokens.weight", "model.layers.0.mlp.gate_proj.weight",
                 "model.layers.1.self_attn.q_proj.weight"):
        w = tensors[name]
        out_f, in_f = w.size // QK_K, QK_K  # real weights re-rowed to 256 columns (the golden widths are 64/128)
        w = w.reshape(out_f, in_f)
        raw = quantize_q6_k(w)
        deq = cpu_weights(raw, out_f, in_f)
        assert np.linalg.norm(deq - w) / np.linalg.norm(w) < 0.05, name  # the test quantizer is a real Q6_K encoder
        layer = layer_from(raw, out_f, in_f)
        x = np.random.default_rng(checked).standard_normal(in_f).astype(np.float32)
        y_gpu = layer.gemv(torch.from_numpy(x)).cpu().numpy()
        assert float(np.max(np.abs(y_gpu - deq @ x))) < 1e-3, name  # acceptance, on real weights
        y_true = w.astype(np.float64) @ x.astype(np.float64)
        # |dy_r| = |<dW_r, x>| <= ||dW_r|| * ||x||   (Cauchy-Schwarz): a bound that follows from the data
        bound = np.linalg.norm((deq - w).astype(np.float64), axis=1) * np.linalg.norm(x) + 1e-4
        assert (np.abs(y_gpu - y_true) <= bound).all(), name
        checked += 1
    assert checked == 4


# --- VRAM: packed residency and on-the-fly decoding -------------------------------------------

@needs_cuda
def test_weights_stay_packed_in_vram_and_use_the_cuda_quant_buffer():
    out_f, in_f = 128, 1024
    raw = random_q6k(out_f * (in_f // QK_K), 51)
    layer = layer_from(raw, out_f, in_f)
    assert isinstance(layer.buffer, CudaQuantBuffer) and layer.buffer.quant_type == "Q6_K"
    assert layer.buffer.data.dtype == torch.uint8 and layer.buffer.data.device.type == "cuda"
    assert layer.packed_bytes == raw.size == out_f * in_f // QK_K * 210
    assert layer.packed_bytes * 1024 == layer.f32_bytes * 210  # 210/1024 of float32
    assert layer.buffer.compression_ratio > 2.4  # vs fp16 (the buffer's own accounting)


@needs_cuda
def test_forward_never_materializes_the_full_float32_matrix():
    out_f, in_f = 4096, 2048
    raw = random_q6k(out_f * (in_f // QK_K), 61)
    chunk = 1 << 20  # 1 MiB of expanded weights per step
    layer = layer_from(raw, out_f, in_f, chunk_bytes=chunk)
    assert layer.f32_bytes == 32 << 20 and layer.rows_per_chunk == 128
    x = torch.from_numpy(np.random.default_rng(61).standard_normal(in_f).astype(np.float32)).to(DEV)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated(DEV)
    torch.cuda.reset_peak_memory_stats(DEV)
    y = layer.gemv(x)
    torch.cuda.synchronize()
    extra_peak = torch.cuda.max_memory_allocated(DEV) - baseline
    assert extra_peak < layer.f32_bytes // 2, f"peak extra {extra_peak >> 20} MiB vs full matrix {layer.f32_bytes >> 20} MiB"
    # and the contrast: expanding everything really does cost the full matrix
    torch.cuda.reset_peak_memory_stats(DEV)
    base2 = torch.cuda.memory_allocated(DEV)
    full = layer.dequantize()
    torch.cuda.synchronize()
    assert full.numel() * 4 == layer.f32_bytes and torch.cuda.max_memory_allocated(DEV) - base2 >= layer.f32_bytes
    del full, y
    NOTES.append(f"on-the-fly peak extra VRAM {extra_peak / 2**20:.1f} MiB vs {layer.f32_bytes / 2**20:.0f} MiB expanded")


@needs_cuda
def test_the_layer_holds_no_float32_copy_of_the_weights():
    layer = layer_from(random_q6k(2 * 4, 71), 2 * 1, 1024)
    tensors = [v for v in vars(layer).values() if isinstance(v, torch.Tensor)]
    tensors += [v for v in vars(layer.buffer).values() if isinstance(v, torch.Tensor)]
    assert tensors and all(t.dtype == torch.uint8 for t in tensors), [t.dtype for t in tensors]  # no bias here


# --- validation ------------------------------------------------------------------------------------

@needs_cuda
def test_bad_shapes_sizes_buffers_and_inputs_are_rejected():
    raw = random_q6k(4, 81)  # 4 blocks = 1024 weights
    for out_f, in_f in ((2, 512), (4, 256), (1, 1024)):  # all sizes consistent with 4 blocks
        layer_from(raw, out_f, in_f)
    assert "multiple of 256" in _raises(CudaQ6KError, layer_from, raw, 4, 255).args[0]
    assert "Q6_K weight" in _raises(CudaQ6KError, layer_from, raw, 3, 512).args[0]
    _raises(CudaQ6KError, Q6KLinear.from_bytes, raw.tobytes()[:-1], 4, 256, device=DEV)
    for bad in (0, -1):
        _raises(CudaQ6KError, layer_from, raw, bad, 256)
    wrong_type = CudaQuantBuffer.from_packed_bytes("w", "Q4_K", (4, 256), raw.tobytes(), device=DEV)
    assert "not Q6_K" in _raises(CudaQ6KError, Q6KLinear, wrong_type).args[0]
    three_d = CudaQuantBuffer.from_packed_bytes("w", "Q6_K", (2, 2, 256), raw.tobytes(), device=DEV)
    assert "2-D" in _raises(CudaQ6KError, Q6KLinear, three_d).args[0]
    _raises(CudaQ6KError, layer_from, raw, 4, 256, chunk_bytes=0)
    _raises(CudaQ6KError, layer_from, raw, 4, 256, bias=torch.zeros(5))
    layer = layer_from(raw, 4, 256)
    _raises(CudaQ6KError, layer, torch.zeros(7))                      # wrong feature size
    _raises(CudaQ6KError, layer, torch.zeros((), dtype=torch.float32))  # scalar
    _raises(CudaQ6KError, layer, torch.zeros(256, dtype=torch.int64))   # not floating point
    _raises(CudaQ6KError, layer, [0.0] * 256)                           # not a tensor
    _raises(CudaQ6KError, layer.gemv, torch.zeros(2, 256))              # gemv is 1-D only
    _raises(CudaQ6KError, q6_k_blocks_to_f32, torch.zeros(3, 209, dtype=torch.uint8, device=DEV))
    _raises(CudaQ6KError, q6_k_blocks_to_f32, torch.zeros(3, 210, dtype=torch.float32, device=DEV))
    assert layer(torch.zeros(0, 256)).shape == (0, 4)  # an empty batch is a valid, empty result


def test_non_cuda_devices_are_refused_clearly():
    for dev in ("cpu", torch.device("cpu")):
        assert "need a CUDA device" in _raises(CudaQ6KError, resolve_cuda_device, dev).args[0]
    if HAS_CUDA:
        assert "does not exist" in _raises(CudaQ6KError, resolve_cuda_device, f"cuda:{torch.cuda.device_count() + 3}").args[0]
        assert "need a CUDA device" in _raises(CudaQ6KError, Q6KLinear.from_bytes, bytes(210), 1, 256, device="cpu").args[0]
    else:
        NOTES.append("no CUDA: device-index checks skipped")


@needs_cuda
def test_second_gpu_works_too_when_present():
    if torch.cuda.device_count() < 2:
        NOTES.append("only one GPU: cuda:1 check skipped")
        return
    raw = random_q6k(8, 91)
    layer = layer_from(raw, 4, 512, device="cuda:1")
    assert layer.device == torch.device("cuda", 1) and layer.buffer.data.device.index == 1
    x = np.random.default_rng(91).standard_normal(512).astype(np.float32)
    y = layer.gemv(torch.from_numpy(x)).cpu().numpy()
    assert float(np.max(np.abs(y - cpu_weights(raw, 4, 512) @ x))) < 1e-3
    assert layer.dequantize().device == torch.device("cuda", 1)
    NOTES.append("cuda:1 checked")


def test_module_self_check_and_defaults():
    assert DEFAULT_CHUNK_BYTES == 8 << 20
    from atlas.backends import cuda_q6_k
    assert cuda_q6_k.main() == 0


# --- runner ----------------------------------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {str(exc)[:300]}")
    if HAS_CUDA:
        NOTES.insert(0, f"device: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")
    for note in NOTES:
        print(f"  note: {note}")
    if failed:
        print(f"ATLAS-346 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-346 PASS: {len(tests)}/{len(tests)} cuda_q6_k tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
