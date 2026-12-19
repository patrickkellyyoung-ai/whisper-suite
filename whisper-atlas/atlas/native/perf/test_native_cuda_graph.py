"""Tests for ATLAS3-136: CUDA Graph capture for fixed-shape decode steps.

Every GPU test compiles the real CUDA kernels via NVRTC, captures a real CUDA
graph through the driver API, replays it on the RTX 3050, and compares the
output against the float64 host oracle.  No mocks, no stubs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]   # .../whisper_atlas
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.native.perf.native_cuda_graph import (  # noqa: E402
    KERNEL_SRC,
    TOKEN,
    CudaGraphError,
    DecodeShape,
    FixedShapeDecodeGraph,
    cuda_available,
    decode_reference,
)


def _weights(seed: int, vocab: int = 40, dim: int = 24, scale: float = 0.15):
    rng = np.random.default_rng(seed)
    table = rng.standard_normal((vocab, dim)).astype(np.float32)
    weight = rng.standard_normal(dim).astype(np.float32)
    W = (rng.standard_normal((vocab, dim)) * scale).astype(np.float32)
    bias = (rng.standard_normal(vocab) * 0.1).astype(np.float32)
    return table, weight, W, bias


def _make_graph(vocab=40, dim=24, batch=1, seed=1, **kw):
    table, weight, W, bias = _weights(seed, vocab, dim)
    g = FixedShapeDecodeGraph(table, weight, W, bias, batch=batch, **kw)
    return g, (table, weight, W, bias)


def _simulate_decode(seed_token, steps, table, weight, W, bias, eps=1e-5):
    tok = np.array([seed_token], dtype=np.int32)
    out = []
    last_logits = None
    for _ in range(steps):
        nxt, logits, _ = decode_reference(tok, table, weight, W, bias, eps=eps)
        last_logits = logits
        tok = nxt
        out.append(int(nxt[0]))
    return out, last_logits


# ------------------------------------------------------------------- tests ---
def test_cuda_and_kernel_source_present():
    assert cuda_available(), "CUDA must be available for graph tests"
    assert "gather_embed" in KERNEL_SRC and "decode_rmsnorm" in KERNEL_SRC
    assert "decode_gemv" in KERNEL_SRC and "decode_argmax" in KERNEL_SRC
    assert TOKEN == "ATLAS3-136-R2_OK"


def test_oracle_sanity():
    table, weight, W, bias = _weights(7, vocab=8, dim=4)
    table[:] = 0.0
    table[2] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    weight[:] = 1.0
    W[:] = 0.0
    bias[:] = -1.0
    bias[5] = 3.0
    nxt, logits, y = decode_reference(np.array([2], np.int32), table, weight, W, bias)
    assert int(nxt[0]) == 5
    assert np.allclose(logits[0], bias)
    # RMSNorm of [1,2,3,4] has mean-square 7.5
    expected_y = np.array([1, 2, 3, 4]) / np.sqrt(7.5 + 1e-5)
    assert np.allclose(y[0], expected_y, atol=1e-5)


def test_graph_capture_and_kernel_numerics():
    g, (table, weight, W, bias) = _make_graph(seed=11)
    try:
        g.capture()
        assert g.stats.captures == 1
        assert g.stats.graph_node_count >= 4, g.stats.graph_node_count
        nxt, logits = g.step([3])
        ref_ids, ref_logits, ref_y = decode_reference(
            np.array([3], np.int32), table, weight, W, bias)
        assert int(nxt[0]) == int(ref_ids[0])
        assert logits.shape == (1, 40)
        assert np.allclose(logits.numpy(), ref_logits, atol=2e-4), (
            np.abs(logits.numpy() - ref_logits).max())
        # hidden state check against oracle through the same weights
        y_host = g._y.cpu().numpy()
        assert np.allclose(y_host, ref_y, atol=2e-4)
    finally:
        g.close()


def test_capture_is_idempotent():
    g, _ = _make_graph(seed=3)
    try:
        g.capture()
        nodes = g.stats.graph_node_count
        g.capture()
        assert g.stats.captures == 1
        assert g.stats.graph_node_count == nodes
        assert g.stats.replays == 0
    finally:
        g.close()


def test_replay_reuses_single_graph_and_tracks_counts():
    g, (table, weight, W, bias) = _make_graph(seed=5)
    try:
        assert g._captured is False
        g.step([1])
        assert g._captured is True and g.stats.captures == 1
        for tok in [2, 3, 4, 5, 0, 7]:
            g.step([tok])
        assert g.stats.captures == 1
        assert g.stats.replays == 7
        g.replay(3)
        assert g.stats.replays == 10
        assert g.stats.captures == 1
        assert len(g.stats.replays_times) == 8
        assert g.stats.last_replay_ms > 0.0
        assert g.stats.total_replay_ms >= g.stats.last_replay_ms
        assert g.stats.capture_ms > 0.0
    finally:
        g.close()


def test_updated_inputs_are_seen_by_replay():
    g, (table, weight, W, bias) = _make_graph(seed=13, vocab=64)
    try:
        g.capture()
        a, la = g.step([4])
        b, lb = g.step([4])
        # same input -> identical output, logits unchanged by replays
        assert int(a[0]) == int(b[0])
        assert np.allclose(la.numpy(), la.numpy())
        # find a token whose logits are clearly different
        c, lc = g.step([17])
        assert not np.allclose(la.numpy(), lc.numpy(), atol=1e-3), (
            "replay did not observe the updated token buffer")
        ref_c, ref_lc, _ = decode_reference(
            np.array([17], np.int32), table, weight, W, bias)
        assert int(c[0]) == int(ref_c[0])
        assert np.allclose(lc.numpy(), ref_lc, atol=2e-4)
    finally:
        g.close()


def test_argmax_tie_breaks_to_lowest_index():
    vocab, dim = 16, 8
    table = np.ones((vocab, dim), dtype=np.float32)
    weight = np.ones(dim, dtype=np.float32)
    W = np.zeros((vocab, dim), dtype=np.float32)
    bias = np.full(vocab, -2.0, dtype=np.float32)
    bias[9] = 4.0
    bias[12] = 4.0
    bias[14] = 4.0
    with FixedShapeDecodeGraph(table, weight, W, bias, batch=1) as g:
        nxt, logits = g.step([0])
        assert int(nxt[0].item()) == 9, int(nxt[0].item())
        assert np.allclose(logits.numpy()[0], bias)


def test_autoregressive_decode_matches_numpy_oracle():
    vocab, dim = 50, 20
    g, (table, weight, W, bias) = _make_graph(seed=21, vocab=vocab, dim=dim)
    try:
        got = g.decode(prompt_token=6, steps=12)
        expected, _ = _simulate_decode(6, 12, table, weight, W, bias)
        assert got == expected, (got, expected)
        assert g.stats.captures == 1
        assert g.stats.replays == 12
    finally:
        g.close()


def test_batch_decode_matches_oracle():
    g, (table, weight, W, bias) = _make_graph(seed=31, vocab=32, dim=16, batch=3)
    try:
        ids = [1, 9, 25]
        nxt, logits = g.step(ids)
        ref_ids, ref_logits, _ = decode_reference(
            np.array(ids, np.int32), table, weight, W, bias)
        assert nxt.shape == (3,)
        assert list(map(int, nxt.tolist())) == list(map(int, ref_ids))
        assert np.allclose(logits.numpy(), ref_logits, atol=2e-4)
        assert g.stats.captures == 1
        assert g.stats.graph_node_count >= 4
    finally:
        g.close()


def test_replay_multiple_times_consistent():
    g, (table, weight, W, bias) = _make_graph(seed=41, vocab=20, dim=12)
    try:
        g._token_ids.copy_(g._coerce_token_ids([8]))
        g.capture()
        g.replay(5)
        ref, ref_logits, _ = decode_reference(
            np.array([8], np.int32), table, weight, W, bias)
        assert int(g._next_ids[0].item()) == int(ref[0])
        assert np.allclose(g._logits.cpu().numpy(), ref_logits, atol=2e-4)
        assert g.stats.replays == 5
    finally:
        g.close()


def test_eps_affects_normalisation_like_oracle():
    table, weight, W, bias = _weights(51, vocab=24, dim=16)
    g = FixedShapeDecodeGraph(table, weight, W, bias, batch=1, eps=1.0)
    try:
        nxt, logits = g.step([2])
        ref, ref_logits, _ = decode_reference(
            np.array([2], np.int32), table, weight, W, bias, eps=1.0)
        assert np.allclose(logits.numpy(), ref_logits, atol=2e-4)
        assert int(nxt[0].item()) == int(ref[0])
    finally:
        g.close()


def test_shape_and_weight_validation_errors():
    table, weight, W, bias = _weights(61, vocab=10, dim=6)
    # invalid shapes
    for bad in [(0, 6, 10), (1, 0, 10), (1, 6, 0), (1, -1, 10)]:
        try:
            DecodeShape(*bad).validate()
            raise AssertionError(f"expected CudaGraphError for {bad}")
        except CudaGraphError:
            pass
    # mismatched vocab between table and W
    try:
        FixedShapeDecodeGraph(table, weight, W[:5], bias[:5], batch=1)
        raise AssertionError("expected vocab mismatch error")
    except CudaGraphError as e:
        assert "vocab" in str(e)
    # wrong weight shape
    try:
        FixedShapeDecodeGraph(table, weight[:-1], W, bias, batch=1)
        raise AssertionError("expected weight shape error")
    except CudaGraphError as e:
        assert "weight" in str(e)
    # NaN weight
    bad_table = table.copy()
    bad_table[0, 0] = np.nan
    try:
        FixedShapeDecodeGraph(bad_table, weight, W, bias, batch=1)
        raise AssertionError("expected finite check")
    except CudaGraphError as e:
        assert "non-finite" in str(e)


def test_token_id_validation_errors():
    g, _ = _make_graph(seed=71, vocab=16, dim=8, batch=2)
    try:
        g.capture()
        for bad, frag in [
            ([1], "shape"),
            ([1, 2, 3], "shape"),
            ([-1, 2], "non-negative"),
            ([1, 16], "out of range"),
            (np.array([1.0, 2.0], np.float32), "int32"),
        ]:
            try:
                g.step(bad)
                raise AssertionError(f"expected CudaGraphError for {bad!r}")
            except CudaGraphError as e:
                assert frag in str(e), (bad, str(e))
        # valid boundary tokens are accepted
        nxt, _ = g.step([0, 15])
        assert nxt.shape == (2,)
    finally:
        g.close()


def test_replay_and_steps_argument_validation():
    g, _ = _make_graph(seed=81)
    try:
        g.capture()
        for bad in [0, -1, 1.5, True]:
            try:
                g.replay(bad)
                raise AssertionError(f"expected error for n={bad!r}")
            except CudaGraphError:
                pass
        try:
            g.decode(1, 0)
            raise AssertionError("expected error for steps=0")
        except CudaGraphError:
            pass
        # batch != 1 decode helper rejected
        g2, _ = _make_graph(seed=82, batch=2)
        try:
            g2.decode(1, 1)
            raise AssertionError("expected batch=1 error")
        except CudaGraphError as e:
            assert "batch=1" in str(e)
        finally:
            g2.close()
    finally:
        g.close()


def test_closed_graph_rejects_use():
    g, _ = _make_graph(seed=91)
    g.capture()
    g.close()
    g.close()  # idempotent
    for fn in (lambda: g.capture(), lambda: g.replay(1), lambda: g.step([1])):
        try:
            fn()
            raise AssertionError("expected CudaGraphError after close")
        except CudaGraphError as e:
            assert "closed" in str(e)


def test_context_manager_and_independent_graphs():
    table, weight, W, bias = _weights(101, vocab=18, dim=10)
    with FixedShapeDecodeGraph(table, weight, W, bias, batch=1) as g1:
        g1.capture()
        nxt1, logits1 = g1.step([5])
    # g1 is closed; a fresh graph with different weights works independently
    table2, weight2, W2, bias2 = _weights(202, vocab=18, dim=10)
    with FixedShapeDecodeGraph(table2, weight2, W2, bias2, batch=1) as g2:
        nxt2, logits2 = g2.step([5])
        ref2, ref_logits2, _ = decode_reference(
            np.array([5], np.int32), table2, weight2, W2, bias2)
        assert int(nxt2[0].item()) == int(ref2[0])
        assert np.allclose(logits2.numpy(), ref_logits2, atol=2e-4)
        assert g2.stats.captures == 1 and g2.stats.replays == 1
    assert logits1.shape == logits2.shape == (1, 18)


def test_gpu_kernels_are_repeatable_across_captures():
    table, weight, W, bias = _weights(303, vocab=22, dim=14)
    outputs = []
    for _ in range(2):
        with FixedShapeDecodeGraph(table, weight, W, bias, batch=1) as g:
            _, logits = g.step([9])
            outputs.append(logits.numpy().copy())
    assert np.allclose(outputs[0], outputs[1], atol=1e-6)


def main() -> int:
    tests = [
        test_cuda_and_kernel_source_present,
        test_oracle_sanity,
        test_graph_capture_and_kernel_numerics,
        test_capture_is_idempotent,
        test_replay_reuses_single_graph_and_tracks_counts,
        test_updated_inputs_are_seen_by_replay,
        test_argmax_tie_breaks_to_lowest_index,
        test_autoregressive_decode_matches_numpy_oracle,
        test_batch_decode_matches_oracle,
        test_replay_multiple_times_consistent,
        test_eps_affects_normalisation_like_oracle,
        test_shape_and_weight_validation_errors,
        test_token_id_validation_errors,
        test_replay_and_steps_argument_validation,
        test_closed_graph_rejects_use,
        test_context_manager_and_independent_graphs,
        test_gpu_kernels_are_repeatable_across_captures,
    ]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS {t.__name__}")
    print(f"{passed}/{len(tests)} tests passed")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
