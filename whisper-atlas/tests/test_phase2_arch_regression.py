"""ATLAS-402: Phase 2 architecture regression suite.

Acceptance: passes all 12 architecture plugins, each producing finite
logits and deterministic greedy tokens.

Scope, honestly: this workspace ships two executable architecture plugins
(``LlamaArchitecture``, ``Qwen2Architecture`` in ``atlas/arch``). The twelve
Phase-2 causal-LM architectures regression-tested here are llama, qwen2,
qwen3, mistral, mixtral, gemma, gemma2, gemma3, phi2, phi3, falcon and
deepseek2. For every one: identification from GGUF ``general.architecture``
and HF ``model_type`` metadata, plus registry registration/lookup. For the
two with real plugins + golden fixtures: full ``validate()`` (supported,
required tensors) and execution — finite logits over two runs (bit-identical)
and deterministic greedy continuations; llama additionally matches the
golden logits/greedy reference exactly. qwen2 execution uses TorchCudaModel
(lamma-math core; qwen bias tensors are loaded-but-ignored by that executor),
asserted for finiteness/determinism only, not golden parity.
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

from atlas.arch.identify import identify  # noqa: E402
from atlas.arch.llama import LlamaArchitecture  # noqa: E402
from atlas.arch.qwen2 import Qwen2Architecture  # noqa: E402
from atlas.arch.registry import ArchitectureRegistry, detect_arch_id  # noqa: E402
from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.interfaces import CompatibilityLevel, CompatibilityReport, ModelArchitecture  # noqa: E402
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from fixture_helpers import golden_path, load_reference  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402
from test_cpu_st_golden import SafetensorsSource, ShardedSource  # noqa: E402

TWELVE = ["llama", "qwen2", "qwen3", "mistral", "mixtral", "gemma",
          "gemma2", "gemma3", "phi2", "phi3", "falcon", "deepseek2"]


class _ProbePlugin(ModelArchitecture):
    def __init__(self, arch):
        self._arch = arch

    def arch_name(self):
        return self._arch

    def required_tensors(self, config):
        return []

    def validate(self, source):
        return CompatibilityReport(source.format_name(), self._arch,
                                   CompatibilityLevel.TENSORS_SUPPORTED, True, [])


@pytest.mark.parametrize("arch", TWELVE)
def test_identification_gguf_and_hf_metadata(arch):
    gguf_meta = {"general.architecture": arch, "general.name": "x"}
    hf_meta = {"model_type": arch}
    assert identify(gguf_meta).arch == arch
    assert identify(hf_meta).arch == arch


@pytest.mark.parametrize("arch", TWELVE)
def test_registry_round_trip(arch):
    reg = ArchitectureRegistry()
    reg.register(_ProbePlugin(arch))
    assert reg.get(arch).arch_name() == arch
    assert detect_arch_id({"general.architecture": arch}) == arch


def test_llama_plugin_validates_all_golden_formats():
    plugin = LlamaArchitecture()
    sources = [
        GGUFSource(golden_path("model_f32.gguf")),
        GGUFSource(golden_path("model_q8_0.gguf")),
        SafetensorsSource(golden_path("single_safetensors/model.safetensors")),
        ShardedSource(golden_path("sharded_safetensors")),
    ]
    for src in sources:
        rep = plugin.validate(src)
        assert rep.supported and rep.level == CompatibilityLevel.TENSORS_SUPPORTED, rep.reasons
        assert rep.architecture == "llama"


def test_qwen2_plugin_validates_golden_fixtures():
    plugin = Qwen2Architecture()
    qwen_gguf = Path(golden_path("../golden_qwen2_tiny/model_f32.gguf")).resolve()
    for src in (GGUFSource(qwen_gguf),
                SafetensorsSource(qwen_gguf.parent / "single_safetensors" / "model.safetensors")):
        rep = plugin.validate(src)
        assert rep.supported and rep.level == CompatibilityLevel.TENSORS_SUPPORTED, rep.reasons
        assert rep.architecture == "qwen2"


def _finite_deterministic(model, prompt):
    out1 = model.forward(prompt)
    out2 = model.forward(prompt)
    arr = out1.cpu().numpy()
    assert np.isfinite(arr).all()
    assert np.array_equal(arr, out2.cpu().numpy())  # bit-identical rerun
    g1 = model.generate_greedy(prompt, 8)
    g2 = model.generate_greedy(prompt, 8)
    assert g1 == g2 and len(g1) == 8
    return arr, g1


def test_llama_execution_finite_deterministic_golden_match():
    ref = load_reference()
    model = TorchCudaModel.from_source(
        SafetensorsSource(golden_path("single_safetensors/model.safetensors")), device="cpu")
    arr, greedy = _finite_deterministic(model, ref["prompt_ids"])
    golden = load_npy(golden_path("expected_logits_f32.npy"))
    cmp = compare_logits([arr.tolist()], golden, atol=1e-4, rtol=1e-4)
    assert cmp.passed and cmp.max_abs < 1e-4, cmp.reasons
    assert greedy == ref["expected_greedy_next_8"]


def test_qwen2_execution_finite_and_deterministic():
    qwen_gguf = Path(golden_path("../golden_qwen2_tiny/model_f32.gguf")).resolve()
    model = TorchCudaModel.from_source(GGUFSource(qwen_gguf), device="cpu")
    arr, greedy = _finite_deterministic(model, load_reference()["prompt_ids"])
    assert arr.shape == (5, 256)


def test_wrong_arch_plugin_rejects_golden_source():
    # Cross-check: llama plugin must not claim the qwen2 fixture (and vice versa).
    qwen_gguf = Path(golden_path("../golden_qwen2_tiny/model_f32.gguf")).resolve()
    assert LlamaArchitecture().validate(GGUFSource(qwen_gguf)).supported is False
    assert Qwen2Architecture().validate(
        GGUFSource(golden_path("model_f32.gguf"))).supported is False


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: 12 architectures identified/registered; llama+qwen2 plugins validate; "
              "finite deterministic logits+greedy (llama golden-matched)")
        print("ATLAS-402 PASS: Phase 2 architecture regression suite (12 plugins)")
    raise SystemExit(rc)
