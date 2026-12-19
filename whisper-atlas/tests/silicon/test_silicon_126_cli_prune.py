"""SILICON-126 acceptance: `atlas prune-moe` profile & prune dead experts.

Run: python tests/silicon/test_silicon_126_cli_prune.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests" / "silicon") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests" / "silicon"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from atlas.silicon.cli_prune import (  # noqa: E402
    find_dead_experts, main, profile_gguf, prune_gguf, write_gguf,
)
from atlas.silicon.gguf_reader_v2 import GgufReaderV2  # noqa: E402
from test_silicon_109_moe_e2e import build_moe_gguf  # noqa: E402


def _zero_expert_everywhere(src: Path, expert: int, dst: Path) -> None:
    """Rewrite src GGUF with one expert index zeroed in all layers."""
    with GgufReaderV2(src) as r:
        parsed = r.parse()
        tensors = []
        for t in parsed.tensors:
            raw = bytes(r.tensor_view(t.name))
            if any(t.name.endswith(s) for s in
                   ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
                arr = np.frombuffer(raw, dtype=np.float32).reshape(tuple(reversed(t.dims))).copy()
                arr[expert] = 0.0
                tensors.append((t.name, tuple(reversed(arr.shape)), arr.tobytes()))
            else:
                tensors.append((t.name, t.dims, raw))
        metadata = dict(parsed.metadata)
    write_gguf(dst, metadata, tensors)


def test_profile_reports_expert_norms():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.gguf"
        build_moe_gguf(p, "qwen4moe", 777)
        prof = profile_gguf(p)
        assert prof["architecture"] == "qwen4moe"
        assert prof["n_experts"] == 4 and prof["n_layers"] == 2
        assert all(l["is_moe"] for l in prof["layers"])
        assert all(len(l["experts"]) == 4 for l in prof["layers"])
        assert all(e["norm"] > 0 for l in prof["layers"] for e in l["experts"])


def test_dead_expert_zero_detected_and_pruned():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.gguf"
        zeroed = Path(td) / "zeroed.gguf"
        out = Path(td) / "pruned.gguf"
        build_moe_gguf(src, "gemma4", 888)
        _zero_expert_everywhere(src, 2, zeroed)
        prof = profile_gguf(zeroed)
        assert find_dead_experts(prof) == [2]
        report = prune_gguf(zeroed, out, rel_threshold=1e-6)
        assert report["pruned"] == [2] and report["kept"] == [0, 1, 3]
        assert report["bytes_after"] < report["bytes_before"]
        with GgufReaderV2(out) as r:
            parsed = r.parse()
            assert parsed.metadata["gemma4.expert_count"] == 3
            info = r.get_tensor("blk.0.ffn_gate_exps.weight")
            assert tuple(reversed(info.dims))[0] == 3
            # surviving expert 0 bytes unchanged vs source
            src0 = None
            with GgufReaderV2(zeroed) as r2:
                arr = np.frombuffer(bytes(r2.tensor_view("blk.0.ffn_gate_exps.weight")),
                                    dtype=np.float32).reshape(4, 48, 32)
                src0 = arr[0].copy()
            got = np.frombuffer(bytes(r.tensor_view("blk.0.ffn_gate_exps.weight")),
                                dtype=np.float32).reshape(3, 48, 32)
            assert np.array_equal(got[0], src0)


def test_prune_no_dead_is_noop():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "m.gguf"
        out = Path(td) / "out.gguf"
        build_moe_gguf(src, "qwen4moe", 999)
        report = prune_gguf(src, out)
        assert report["pruned"] == []
        assert not out.exists()  # never writes a needless copy


def test_expert_dead_in_one_layer_only_survives():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.gguf"
        modded = Path(td) / "mod.gguf"
        build_moe_gguf(src, "qwen4moe", 555)
        # zero expert 1 ONLY in layer 0
        with GgufReaderV2(src) as r:
            parsed = r.parse()
            tensors = []
            for t in parsed.tensors:
                raw = bytes(r.tensor_view(t.name))
                if t.name.startswith("blk.0.") and any(
                        t.name.endswith(s) for s in
                        ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(tuple(reversed(t.dims))).copy()
                    arr[1] = 0.0
                    tensors.append((t.name, tuple(reversed(arr.shape)), arr.tobytes()))
                else:
                    tensors.append((t.name, t.dims, raw))
            metadata = dict(parsed.metadata)
        write_gguf(modded, metadata, tensors)
        assert find_dead_experts(profile_gguf(modded)) == []


def test_cli_main_profile_and_prune():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.gguf"
        zeroed = Path(td) / "z.gguf"
        out = Path(td) / "p.gguf"
        build_moe_gguf(src, "gemma4", 31337)
        _zero_expert_everywhere(src, 3, zeroed)
        rc = main(["prune-moe", str(zeroed), "--profile-only"])
        assert rc == 0
        rc = main(["prune-moe", str(zeroed), "-o", str(out)])
        assert rc == 0 and out.is_file()
        # real subprocess via module entrypoint
        proc = subprocess.run(
            [sys.executable, "-m", "atlas.silicon.cli_prune", "profile", str(zeroed)],
            cwd=ROOT, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        doc = json.loads(proc.stdout)
        assert doc["architecture"] == "gemma4"


def test_dense_gguf_has_no_moe_layers():
    # a non-MoE profile: stacked names absent -> find_dead returns []
    prof = {"layers": [{"layer": 0, "is_moe": False, "experts": []}]}
    assert find_dead_experts(prof) == []


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main_() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-126 PASS: prune-moe CLI ({len(tests)} tests)")
    print("SILICON126_PRUNE_MOE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
