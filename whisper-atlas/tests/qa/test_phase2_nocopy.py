# ATLAS-434: Phase 2 no-copy filesystem audit.
#
# Monitors filesystem writes across the full GGUF lifecycle -
# discovery, registration, loading/dequantization, MoE expert
# slicing (inference reads), and unloading - on a COPY of the golden
# fixtures inside a fresh temp dir, and proves:
#   * the copied model tree is bit-identical (size + sha256 + mtime)
#     before and after the whole pipeline;
#   * the only file created anywhere is the registry SQLite DB in the
#     temp dir (registration is reference-only);
#   * the workspace census shows every .gguf/.safetensors byte living
#     under fixtures/ - zero duplicate or converted weight files.
#
# Run: python tests/qa/test_phase2_nocopy.py
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.discovery import scan_roots  # noqa: E402
from atlas.inspector import inspect_model  # noqa: E402
from atlas.arch.gguf_mapper import GgufNameMapper  # noqa: E402
from atlas.moe.expert_cache import ExpertCache  # noqa: E402
from atlas.moe.expert_slice import ExpertSlicer  # noqa: E402
from atlas.registry import ModelRegistry  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
SKIP_DIRS = {"target", "venv", ".venv", "node_modules", ".git", "__pycache__"}


def snapshot(root: Path) -> dict[str, tuple[int, str, int]]:
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            result[rel] = (p.stat().st_size,
                           hashlib.sha256(p.read_bytes()).hexdigest(),
                           p.stat().st_mtime_ns)
    return result


def weight_census() -> dict[str, int]:
    out = {}
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".gguf", ".safetensors"):
            rel = p.relative_to(ROOT).as_posix()
            if rel.split("/")[0] in SKIP_DIRS:
                continue
            out[rel] = p.stat().st_size
    return out


def test_pipeline_leaves_copied_tree_byte_identical():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        tree = td / "golden_copy"
        shutil.copytree(FIXTURE, tree)
        before = snapshot(tree)
        db_path = td / "registry.db"

        # 1. Discovery (read-only scan of the copied tree).
        found = scan_roots([tree])
        names = {Path(f.path).name: f.format for f in found}
        assert names.get("model_f32.gguf") == "gguf"
        assert "single_safetensors" in names and names["single_safetensors"] == "safetensors"

        # 2. Registration (registry DB only - in temp, never beside models).
        registry = ModelRegistry(db_path=str(db_path))
        model = registry.register_model(str(tree / "model_f32.gguf"), alias="golden-copy")
        assert [m.alias for m in registry.list_models()] == ["golden-copy"]
        assert not (tree / "registry.db").exists()

        # 3. Loading: inspect + map + dequantize (mmap reads only).
        info = inspect_model(tree / "model_f32.gguf")
        assert info["tensor_count"] == 21 and info["arch"] == "llama"
        mapper = GgufNameMapper("llama")
        with GgufTensorSource(tree / "model_f32.gguf") as src:
            roles = mapper.map_all([t.name for t in src.list_tensors()])
            assert mapper.all_known() and len(roles) == 21
            tensors = src.dequantize_all()
            assert tensors["lm_head.weight"].dtype == np.float32

        # 4. MoE inference reads: slice synthetic packed experts + cache.
        packed = np.arange(8 * 4 * 16, dtype=np.float32).tobytes()
        slicer = ExpertSlicer(packed, n_experts=8, out_features=4,
                              in_features=16, ggml_type="F32")
        gathered = slicer.gather([2, 5])
        assert len(gathered) == 2
        cache = ExpertCache(vram_budget_bytes=4096, ram_budget_bytes=8192)
        for idx in (2, 5):
            cache.put(f"expert-{idx}", slicer.view(idx).tobytes())
        assert cache.get("expert-2") == slicer.view(2).tobytes()
        slicer.release()
        cache.clear()

        # 5. Unloading: unregister + verify registry-selective removal.
        assert registry.unregister_model("golden-copy") is True
        assert registry.list_models() == []

        after = snapshot(tree)
        assert before == after, (
            "model tree changed during pipeline: "
            f"{[k for k in before if before.get(k) != after.get(k)]} "
            f"(added: {sorted(set(after) - set(before))})")
        # The only new file in the temp workspace is the registry DB.
        new_files = sorted(p.relative_to(td).as_posix()
                           for p in td.rglob("*") if p.is_file()
                           and p.relative_to(td).as_posix() not in
                           {f"golden_copy/{k}" for k in before})
        assert new_files == ["registry.db"], new_files
        print(f"  tree unchanged: {len(after)} files bit-identical; new files: {new_files}")


def test_workspace_weight_census_no_duplicates_or_conversions():
    census = weight_census()
    assert census, "no weight files found at all (fixture tree missing?)"
    outsiders = [rel for rel in census if not rel.startswith("fixtures/")]
    assert not outsiders, f"weight files outside fixtures/: {outsiders}"
    # No two physically distinct paths share bytes (duplicate detection).
    by_hash: dict[str, str] = {}
    for rel in census:
        digest = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert digest not in by_hash, f"duplicate weight content: {rel} == {by_hash[digest]}"
        by_hash[digest] = rel
    print(f"  census: {len(census)} weight files, all under fixtures/, all unique hashes")


def test_original_fixture_tree_untouched_by_audit():
    before = snapshot(FIXTURE)
    with GgufTensorSource(FIXTURE / "model_f32.gguf") as src:
        src.dequantize_all()
        src.q8_scales()
    inspect_model(FIXTURE / "model_f32.gguf")
    scan_roots([FIXTURE])
    after = snapshot(FIXTURE)
    assert before == after, "audit pipeline wrote into the golden fixture tree"


test_pipeline_leaves_copied_tree_byte_identical()
test_workspace_weight_census_no_duplicates_or_conversions()
test_original_fixture_tree_untouched_by_audit()

print("ATLAS-434 PASS: discovery/register/load/MoE/unload leave zero duplicate or converted weight files (hash-verified)")
print("ATLAS434_PHASE2_NOCOPY_OK")
