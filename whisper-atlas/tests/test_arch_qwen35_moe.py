"""ATLAS-387 acceptance: qwen35moe/qwen4exp plugins + synthetic 256-expert forward.

pytest tests/test_arch_qwen35_moe.py — tensor mapping validation (stacked
GGUF-style and fused/per-expert HF layouts), QK-norm tensors required,
wrong-arch rejection, and a lazy top-k MoE forward over 256 experts that
matches a dense reference loop, stays finite with NaN-poisoned unselected
experts (proving lazy selection), and is deterministic.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from atlas.arch.qwen35_moe import (  # noqa: E402
    Qwen35MoEArchitecture,
    Qwen4ExpArchitecture,
    expected_tensors,
    moe_ffn_forward,
    parse_config,
)
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402

H, LAYERS, VOCAB, E, MI, TOPK = 8, 2, 16, 256, 4, 8


def _cfg(arch="qwen35moe"):
    return {"model_type": arch, "hidden_size": H, "num_hidden_layers": LAYERS,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "intermediate_size": 16, "moe_intermediate_size": MI,
            "num_experts": E, "num_experts_per_tok": TOPK,
            "vocab_size": VOCAB, "max_position_embeddings": 128,
            "tie_word_embeddings": False, "shared_expert": True,
            "use_qk_norm": True}


class FakeSource(TensorSource):
    def __init__(self, arch, tensors):
        self._arch = arch
        self._tensors = tensors

    def format_name(self):
        return "safetensors"

    def metadata(self):
        return {"config": _cfg(self._arch)}

    def list_tensors(self):
        return list(self._tensors)

    def read_tensor_view(self, name):
        raise NotImplementedError("validation-only source")

    def close(self):
        pass


def _tensors_for(arch, style="fused"):
    cfg = parse_config(_cfg(arch))
    out = []
    for name, shape in expected_tensors(cfg).items():
        if "gate_up_proj" in name:
            if style == "fused":
                out.append(TensorInfo(name, shape, "F32", 0, 0, "x"))
            continue
        if ".mlp.experts.down_proj" in name:
            if style == "fused":
                out.append(TensorInfo(name, shape, "F32", 0, 0, "x"))
            continue
        out.append(TensorInfo(name, shape, "F32", 0, 0, "x"))
    if style == "separate":
        for n in range(LAYERS):
            p = f"model.layers.{n}"
            out.append(TensorInfo(f"{p}.mlp.experts.gate_proj", (E, MI, H), "F32", 0, 0, "x"))
            out.append(TensorInfo(f"{p}.mlp.experts.up_proj", (E, MI, H), "F32", 0, 0, "x"))
            out.append(TensorInfo(f"{p}.mlp.experts.down_proj", (E, H, MI), "F32", 0, 0, "x"))
    if style == "per_expert":
        for n in range(LAYERS):
            p = f"model.layers.{n}"
            for e in range(E):
                out.append(TensorInfo(f"{p}.mlp.experts.{e}.gate_proj.weight", (MI, H), "F32", 0, 0, "x"))
                out.append(TensorInfo(f"{p}.mlp.experts.{e}.up_proj.weight", (MI, H), "F32", 0, 0, "x"))
                out.append(TensorInfo(f"{p}.mlp.experts.{e}.down_proj.weight", (H, MI), "F32", 0, 0, "x"))
    return out


@pytest.mark.parametrize("arch,plugin", [("qwen35moe", Qwen35MoEArchitecture),
                                         ("qwen4exp", Qwen4ExpArchitecture)])
@pytest.mark.parametrize("style", ["fused", "separate", "per_expert"])
def test_plugin_validates_all_layouts(arch, plugin, style):
    rep = plugin().validate(FakeSource(arch, _tensors_for(arch, style)))
    assert rep.supported, rep.reasons
    assert rep.architecture == arch


def test_missing_experts_and_qk_norm_rejected():
    tensors = [t for t in _tensors_for("qwen35moe", "fused")
               if "gate_up_proj" not in t.name and "down_proj" not in t.name]
    rep = Qwen35MoEArchitecture().validate(FakeSource("qwen35moe", tensors))
    assert rep.supported is False
    assert any("expert" in r for r in rep.reasons)
    tensors2 = [t for t in _tensors_for("qwen35moe", "fused") if "q_norm" not in t.name]
    rep2 = Qwen35MoEArchitecture().validate(FakeSource("qwen35moe", tensors2))
    assert rep2.supported is False and any("q_norm" in r for r in rep2.reasons)


def test_wrong_arch_and_bad_config_rejected():
    rep = Qwen35MoEArchitecture().validate(FakeSource("qwen4exp", _tensors_for("qwen4exp")))
    assert rep.supported is False
    bad = _cfg()
    del bad["hidden_size"]
    with pytest.raises(Exception):
        parse_config(bad)


def test_expected_tensors_shape_contract():
    cfg = parse_config(_cfg())
    exp = expected_tensors(cfg)
    assert exp["model.layers.0.mlp.gate.weight"] == (E, H)
    assert exp["model.layers.0.mlp.experts.gate_up_proj"] == (E, 2 * MI, H)
    assert exp["model.layers.0.mlp.experts.down_proj"] == (E, H, MI)
    assert exp["model.layers.0.self_attn.q_norm.weight"] == (H // 4,)
    assert exp["model.layers.1.mlp.shared_expert.down_proj.weight"] == (H, MI)


def _dense_reference(x, router, eg, eu, ed, top_k, shared=None):
    probs = torch.softmax(x @ router.T, dim=-1)
    topw, topi = torch.topk(probs, k=top_k, dim=-1)
    topw = topw / topw.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(x)
    for tok in range(x.shape[0]):
        acc = torch.zeros(x.shape[-1])
        for slot in range(top_k):
            e = int(topi[tok, slot])
            acc = acc + topw[tok, slot] * (torch.nn.functional.silu(x[tok] @ eg[e].T)
                                           * (x[tok] @ eu[e].T)) @ ed[e].T
        out[tok] = acc
    if shared is not None:
        sg, su, sd = shared
        out = out + (F.silu(x @ sg.T) * (x @ su.T)) @ sd.T
    return out


def test_synthetic_256_expert_forward_matches_dense_and_lazy():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(5, H, generator=g)
    router = torch.randn(E, H, generator=g) * 0.3
    eg = torch.randn(E, MI, H, generator=g) * 0.3
    eu = torch.randn(E, MI, H, generator=g) * 0.3
    ed = torch.randn(E, H, MI, generator=g) * 0.3
    shared = tuple(torch.randn(s, generator=g) * 0.3
                   for s in [(MI, H), (MI, H), (H, MI)])
    out = moe_ffn_forward(x, router, eg, eu, ed, top_k=2, shared=shared)
    ref = _dense_reference(x, router, eg, eu, ed, 2, shared)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    # Deterministic rerun.
    out2 = moe_ffn_forward(x, router, eg, eu, ed, top_k=2, shared=shared)
    assert torch.equal(out, out2)
    # Laziness: poison every expert except the forced top-2 with NaN; a
    # dense implementation would propagate NaNs, lazy selection must not.
    router2 = torch.zeros(E, H)
    router2[0] = x[0] * 100 + 50
    router2[1] = x[0] * 100 + 40
    eg2, eu2, ed2 = eg.clone(), eu.clone(), ed.clone()
    eg2[2:] = float("nan"); eu2[2:] = float("nan"); ed2[2:] = float("nan")
    out3 = moe_ffn_forward(x[:1], router2, eg2, eu2, ed2, top_k=2)
    assert torch.isfinite(out3).all()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: qwen35moe/qwen4exp plugins validate (stacked/fused/per-expert); "
              "256-expert lazy MoE forward matches dense reference")
        print("ATLAS-387 PASS: Qwen3.5-MoE & Qwen4Exp 256-expert architecture plugin")
    raise SystemExit(rc)
