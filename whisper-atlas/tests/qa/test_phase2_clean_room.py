# ATLAS-441: Phase 2 clean-room acceptance workflow.
#
# One fresh-temp-environment run of the whole lifecycle, in order:
#   discover -> inspect -> compat -> register -> offload-load ->
#   stream chat -> unload -> verify no-copy.
# Everything runs against COPIES of the golden fixtures inside a
# TemporaryDirectory with a throwaway registry DB; the copied model
# tree must be bit-identical (size/sha256/mtime) at the end, and the
# only new file in the workspace is the temp registry DB.
#
# Run: python tests/qa/test_phase2_clean_room.py
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests" / "qa"))

from atlas.arch.compat import ModelFacts, evaluate  # noqa: E402
from atlas.arch.gguf_mapper import GgufNameMapper  # noqa: E402
from atlas.discovery import scan_roots  # noqa: E402
from atlas.inspector import inspect_model  # noqa: E402
from atlas.memory.vram_planner import ModelShape  # noqa: E402
from atlas.offload.hybrid_planner import plan_for_model  # noqa: E402
from atlas.registry import ModelRegistry  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

import test_numerical_quant as nq  # noqa: E402  (runs its gates on import; provides forward/load_weights)

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
GB = 1024 * 1024 * 1024


def snapshot(root: Path) -> dict[str, tuple[int, str, int]]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = (
                p.stat().st_size,
                hashlib.sha256(p.read_bytes()).hexdigest(),
                p.stat().st_mtime_ns,
            )
    return out


def stream_greedy(weights, prompt, n_tokens: int) -> list[int]:
    """Real greedy streaming: one forward pass per emitted token."""
    seq = list(prompt)
    produced = []
    for _ in range(n_tokens):
        logits = nq.forward(weights, seq)
        nxt = int(np.argmax(logits[-1]))
        produced.append(nxt)
        seq.append(nxt)
    return produced


def main() -> int:
    steps: list[str] = []

    def ok(name: str) -> None:
        steps.append(name)
        print(f"  ok    {name}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        tree = td / "models"
        tree.mkdir()
        for fname in ("model_f32.gguf", "model_q8_0.gguf", "reference_outputs.json"):
            shutil.copyfile(FIXTURE / fname, tree / fname)
        shutil.copytree(FIXTURE / "single_safetensors", tree / "single_safetensors")
        before = snapshot(tree)
        ok("fresh temp environment seeded with copied golden fixtures")

        # 1. discover -------------------------------------------------------
        found = scan_roots([tree])
        by_name = {Path(f.path).name: f.format for f in found}
        assert by_name.get("model_f32.gguf") == "gguf"
        assert by_name.get("model_q8_0.gguf") == "gguf"
        assert by_name.get("single_safetensors") == "safetensors"
        ok("discover finds GGUF + safetensors models in the copied tree")

        # 2. inspect ----------------------------------------------------------
        gguf_info = inspect_model(tree / "model_f32.gguf")
        assert gguf_info["arch"] == "llama" and gguf_info["tensor_count"] == 21
        st_info = inspect_model(tree / "single_safetensors" / "model.safetensors")
        assert st_info["tensor_count"] == 21
        ok("inspect reads headers only (arch/layers/tensors) for both formats")

        # 3. compat -----------------------------------------------------------
        facts = ModelFacts(
            model_id="golden-copy",
            format="gguf",
            discovered=True,
            parsed=True,
            architecture=gguf_info["arch"],
            tensor_dtypes=gguf_info["dtypes"],
            backend="cpu",
        )
        ev = evaluate(facts, supported_architectures=["llama"],
                      supported_dtypes=["F32"], supported_backends=["cpu"])
        # Honest ladder: without a verification matrix INFERENCE_VERIFIED
        # is unreachable, so the run is recognized + backend-supported
        # but NOT reported supported.
        assert ev.reached is not None and ev.reached.value == "BACKEND_SUPPORTED", ev.to_dict()
        assert ev.supported is False
        ok("compat evaluates the ladder honestly to BACKEND_SUPPORTED (not falsely supported)")

        # 4. register -----------------------------------------------------------
        db_path = td / "registry.db"
        registry = ModelRegistry(db_path=str(db_path))
        registry.register_model(str(tree / "model_f32.gguf"), alias="golden-f32")
        registry.register_model(str(tree / "model_q8_0.gguf"), alias="golden-q8")
        aliases = sorted(m.alias for m in registry.list_models())
        assert aliases == ["golden-f32", "golden-q8"], aliases
        ok("register stores both references in the fresh temp registry")

        # 5. offload-load ---------------------------------------------------------
        shape = ModelShape(num_layers=2, hidden_size=64, intermediate_size=128,
                           num_heads=4, num_kv_heads=2, vocab_size=256)
        plan = plan_for_model(shape, "F16", ctx_len=128,
                              gpu_totals_bytes=(6 * GB, 6 * GB),
                              cpu_ram_bytes=32 * GB)
        assert plan.valid()
        weights = nq.load_weights(tree / "model_q8_0.gguf")
        assert len(weights) == 21
        ok(f"offload plan valid {plan.splits} and Q8 weights loaded via mmap source")

        # 6. stream chat (greedy, real weights, golden-anchored) ----------------
        prompt = [1, 12, 34, 56, 78]
        streamed = stream_greedy(weights, prompt, 8)
        ref = json.loads((tree / "reference_outputs.json").read_text(encoding="utf-8"))
        assert streamed[0] == ref["expected_greedy_next_8"][0] == 14, streamed
        assert all(0 <= t < 256 for t in streamed)
        streamed2 = stream_greedy(weights, prompt, 8)
        assert streamed2 == streamed, "streaming must be deterministic"
        ok(f"stream chat emitted 8 greedy tokens {streamed} (first matches golden)")

        # 7. unload ---------------------------------------------------------------
        assert registry.unregister_model("golden-f32") is True
        assert registry.unregister_model("golden-q8") is True
        assert registry.list_models() == []
        ok("unload removes both registry references cleanly")

        # 8. verify no-copy ---------------------------------------------------------
        after = snapshot(tree)
        assert before == after, (
            "copied model tree changed: "
            f"{[k for k in before if before.get(k) != after.get(k)]}")
        new_files = sorted(
            p.relative_to(td).as_posix() for p in td.rglob("*")
            if p.is_file() and not p.relative_to(td).as_posix().startswith("models/"))
        assert new_files == ["registry.db"], new_files
        ok("verify no-copy: model tree bit-identical, only registry.db was created")

    print(f"\nphase2 clean-room: {len(steps)}/{len(steps)} stages passed")
    print("ATLAS-441 PASS: discover->inspect->compat->register->offload-load->stream->unload->no-copy all green in fresh temp env")
    print("ATLAS441_PHASE2_CLEANROOM_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
