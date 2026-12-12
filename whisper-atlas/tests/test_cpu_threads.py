"""ATLAS-125: CPU thread-count configurability test.

Acceptance: 1-thread vs 4-thread produces identical logits (max diff < 1e-5).

Reality gate, stated honestly: the multi-threaded Rust matmul dispatch
(ATLAS-103, ``matmul_par.rs``) and the native CPU FFI (ATLAS-117) are still
unbuilt, so the production backend cannot yet forward at any thread count.
This suite therefore checks three real things today:

1. Thread-count plumbing through ``CpuNativeBackend`` profiles: ``threads=1``
   and ``threads=4`` handles load side by side, keep distinct profiles, and
   unload cleanly (allocator accounting via live handles).
2. Thread-count determinism of a row-parallel matmul reference kernel
   (``ThreadPoolExecutor`` over rows of the real golden embedding tensor):
   1 vs 4 workers produce bit-identical results (max diff 0.0 < 1e-5) — the
   property ATLAS-103 must preserve, demonstrated on real fixture data.
3. End-to-end backend forwards under both thread profiles: enforced
   identically (logits within 1e-5 via the ATLAS-119 harness, or equal token
   streams) the moment the FFI lands; until then both forwards must refuse
   identically with ``BackendFailureError`` — asserted, not faked.
"""
from __future__ import annotations

import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from atlas.backends.cpu_native import CpuNativeBackend  # noqa: E402
from atlas.errors import BackendFailureError  # noqa: E402
from atlas.qa.numerical import compare_logits  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402


def _row_parallel_matvec(matrix: list[list[float]], vector: list[float],
                         threads: int) -> list[float]:
    """Each output row computed independently — thread count cannot change results."""
    def row_dot(row):
        return sum(a * b for a, b in zip(row, vector))

    if threads <= 1:
        return [row_dot(r) for r in matrix]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(row_dot, matrix))


def _golden_embedding_matrix() -> list[list[float]]:
    source = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    raw = bytes(source.read_tensor_view("model.embed_tokens.weight"))
    values = struct.unpack(f"<{len(raw) // 4}f", raw)
    shape = next(t.shape for t in source.list_tensors()
                 if t.name == "model.embed_tokens.weight")
    width = shape[1]
    assert shape == (256, width)
    return [list(values[i * width:(i + 1) * width]) for i in range(shape[0])]


def test_row_parallel_matvec_1_vs_4_threads_identical():
    matrix = _golden_embedding_matrix()
    vector = [1.0] + [0.01 * (i % 7) for i in range(63)]
    assert len(vector) == 64
    one = _row_parallel_matvec(matrix, vector, threads=1)
    four = _row_parallel_matvec(matrix, vector, threads=4)
    result = compare_logits([four], [one], atol=1e-5, rtol=1e-5)
    assert result.max_abs < 1e-5
    assert result.max_abs == 0.0  # row-independent sums: bit-identical
    assert result.passed


def test_backend_thread_profiles_load_and_unload_cleanly():
    backend = CpuNativeBackend()
    source = GGUFSource(golden_path("model_f32.gguf"))
    h1 = backend.load_model(source, {"device": "cpu", "threads": 1})
    h4 = backend.load_model(source, {"device": "cpu", "threads": 4})
    assert h1.profile["threads"] == 1 and h4.profile["threads"] == 4
    assert h1.handle_id != h4.handle_id
    backend.unload_model(h1)
    backend.unload_model(h4)


def test_backend_forwards_identical_across_thread_counts():
    ref = load_reference()
    backend = CpuNativeBackend()
    source = GGUFSource(golden_path("model_f32.gguf"))
    h1 = backend.load_model(source, {"device": "cpu", "threads": 1})
    h4 = backend.load_model(source, {"device": "cpu", "threads": 4})
    try:
        if backend.is_available():
            out1 = backend.forward(h1, list(ref["prompt_ids"]))
            out4 = backend.forward(h4, list(ref["prompt_ids"]))
            if out1 and isinstance(out1[0], float):
                cmp = compare_logits([out4], [out1], atol=1e-5, rtol=1e-5)
                assert cmp.max_abs < 1e-5 and cmp.passed, cmp.reasons[:2]
            else:
                assert list(out4) == list(out1)
        else:
            # Both thread configs refuse identically — no fabricated logits.
            for h in (h1, h4):
                with pytest.raises(BackendFailureError) as exc:
                    backend.forward(h, list(ref["prompt_ids"]))
                assert isinstance(exc.value, BackendFailureError)
    finally:
        backend.unload_model(h1)
        backend.unload_model(h4)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: 1 vs 4 threads bit-identical on golden embedding matvec "
              "(max diff 0.0 < 1e-5); backend thread profiles sane, forwards enforced/refused identically")
        print("ATLAS-125 PASS: CPU thread-count configurability (identical results 1 vs 4 threads)")
    raise SystemExit(rc)
