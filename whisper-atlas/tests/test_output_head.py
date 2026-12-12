"""ATLAS-400 acceptance: tied/untied GGUF output-head verification.

pytest tests/test_output_head.py — tied (token_embd / embed_tokens) and
untied (output.weight / lm_head.weight) heads produce identical logits for
identical matrices, across F32/F16/BF16 decodings and Q4_K/Q6_K block
dequantization (checked against atlas.quant.k_quants and hand-computed
values), plus transposed-storage orientation and the real golden GGUF.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

from atlas.arch.output_head import (  # noqa: E402
    build_output_head,
    dequantize_weight,
    head_from_bytes,
    resolve_output_tensor,
)
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402
from atlas.quant.k_quants import dequantize as k_dequantize  # noqa: E402
from fixture_helpers import golden_path  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402

VOCAB, HID = 8, 4
W = np.arange(VOCAB * HID, dtype=np.float32).reshape(VOCAB, HID) / 7.0
H = np.array([[0.5, -1.0, 2.0, 0.25]], dtype=np.float32)
EXPECTED = H @ W.T


class DictSource(TensorSource):
    """Minimal TensorSource over {name: (dtype, shape, raw_bytes)}."""

    def __init__(self, tensors: dict):
        self._t = {}
        for name, (dtype, shape, raw) in tensors.items():
            self._t[name] = TensorInfo(name, tuple(shape), dtype, 0, len(raw), name)
            self._raw = getattr(self, "_raw", {})
            self._raw[name] = raw

    def format_name(self):
        return "gguf"

    def metadata(self):
        return {}

    def list_tensors(self):
        return list(self._t.values())

    def read_tensor_view(self, name):
        return memoryview(self._raw[name])

    def close(self):
        pass


def _f32_bytes(a):
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


def _logits(head):
    return head.forward(torch.tensor(H)).numpy()


def test_tied_and_untied_f32_logits_match_reference():
    tied = head_from_bytes(_f32_bytes(W), "F32", W.shape, tied=True)
    untied = head_from_bytes(_f32_bytes(W), "F32", W.shape, tied=False)
    assert tied.tied is True and untied.tied is False
    np.testing.assert_allclose(_logits(tied), EXPECTED, rtol=0, atol=0)
    np.testing.assert_allclose(_logits(untied), EXPECTED, rtol=0, atol=0)


def test_resolve_prefers_explicit_head_over_tied():
    src = DictSource({
        "token_embd.weight": ("F32", W.shape, _f32_bytes(W)),
        "output.weight": ("F32", W.shape, _f32_bytes(W * 2)),
    })
    info, tied = resolve_output_tensor(src.list_tensors())
    assert info.name == "output.weight" and tied is False
    head = build_output_head(src)
    np.testing.assert_allclose(_logits(head), H @ (W * 2).T, rtol=0, atol=0)


def test_tied_gguf_and_safetensors_names():
    for tied_name in ("token_embd.weight", "model.embed_tokens.weight"):
        src = DictSource({tied_name: ("F32", W.shape, _f32_bytes(W))})
        head = build_output_head(src)
        assert head.tied is True and head.source_name == tied_name
        np.testing.assert_allclose(_logits(head), EXPECTED, rtol=0, atol=0)


def test_transposed_storage_orientation():
    head = head_from_bytes(_f32_bytes(W.T.copy()), "F32", (HID, VOCAB),
                           tied=True, vocab=VOCAB, hidden=HID)
    assert head.transposed is True and tuple(head.weight.shape) == (VOCAB, HID)
    np.testing.assert_allclose(_logits(head), EXPECTED, rtol=0, atol=0)


def test_f16_bf16_decode_exact_values():
    w16 = W.astype("<f2")
    head16 = head_from_bytes(w16.tobytes(), "F16", W.shape, tied=True)
    np.testing.assert_allclose(head16.weight.numpy(), w16.astype(np.float32), rtol=0, atol=0)
    bits = (w16.view("<u2").astype(np.uint32) << 16).view("<f4")
    headbf = head_from_bytes(w16.tobytes(), "BF16", W.shape, tied=True)
    np.testing.assert_allclose(headbf.weight.numpy(), bits.astype(np.float32), rtol=0, atol=0)


def test_q4k_q6k_dequant_wiring_matches_reference():
    rng = np.random.default_rng(7)
    for qtype, block_bytes in (("Q4_K", 144), ("Q6_K", 210)):
        raw = rng.integers(0, 256, size=block_bytes * 3, dtype=np.uint8).tobytes()
        got = dequantize_weight(raw, qtype, (3 * 256,))
        want = k_dequantize(raw, qtype)
        np.testing.assert_array_equal(got, want)
        zero = dequantize_weight(bytes(block_bytes), qtype, (256,))
        assert np.all(zero == 0)
    # Spot-check a hand-built Q6_K block: d=1.0 (f16 @208), scales all 1 (int8 @192..208
    # = 1), ql bytes 32 (low nibble 0, high 0), qh 0 -> every value (0)-32 = -32.
    blk = bytearray(210)
    blk[192:208] = b"\x01" * 16
    blk[208:210] = np.float16(1.0).tobytes()
    vals = dequantize_weight(bytes(blk), "Q6_K", (256,))
    assert np.all(vals == -32.0)


def test_missing_head_and_bad_dtype_raise():
    with pytest.raises(ValueError, match="no output head"):
        resolve_output_tensor([TensorInfo("blk.0.weight", (4, 4), "F32", 0, 64, "x")])
    with pytest.raises(ValueError, match="unsupported output-head dtype"):
        dequantize_weight(b"\x00" * 32, "Q2_K", (8,))


def test_real_golden_gguf_untied_head_matches_lm_head():
    src = GGUFSource(golden_path("model_f32.gguf"))
    head = build_output_head(src, vocab=256, hidden=64)
    assert head.source_name == "lm_head.weight" and head.tied is False
    assert tuple(head.weight.shape) == (256, 64)
    info = next(t for t in src.list_tensors() if t.name == "lm_head.weight")
    raw = bytes(src.read_tensor_view("lm_head.weight"))
    want = np.frombuffer(raw[: 256 * 64 * 4], dtype="<f4").reshape(256, 64)
    np.testing.assert_allclose(head.weight.numpy(), want, rtol=0, atol=0)
    h = torch.zeros(1, 64); h[0, 0] = 1.0
    np.testing.assert_allclose(head.forward(h).numpy()[0], want[:, 0], rtol=0, atol=0)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: tied & untied output heads match reference across F32/F16/BF16/Q4_K/Q6_K")
        print("ATLAS-400 PASS: tied embedding & transposed output head handler")
    raise SystemExit(rc)
