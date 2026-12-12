"""Zero-copy audit under multi-GPU offloading (ATLAS-220).

Runs ``NoCopyAudit`` during dual-GPU split and partial CPU+GPU offload to
verify zero weight files are written to disk.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.memory.shared_weights import SharedWeightRegistry
from atlas.nocopy_audit import NoCopyAudit


def test_offload_nocopy() -> None:
    """Verify dual-GPU split and partial offload write 0 weight files to disk."""
    with tempfile.TemporaryDirectory(prefix="atlas_offload_nocopy_") as tmp:
        workspace = Path(tmp)
        sources_dir = workspace / "sources"
        runtime_dir = workspace / "runtime"
        sources_dir.mkdir()
        runtime_dir.mkdir()

        model_file = sources_dir / "llama-dual.gguf"
        model_file.write_bytes(b"GGUF" + b"\x55" * 4096)

        registry = SharedWeightRegistry()

        with NoCopyAudit(workspace) as audit:
            # Dual-GPU split: GPU 0 gets layers 0..15, GPU 1 gets layers 16..31
            h_gpu0 = registry.acquire(model_file, device="cuda:0")
            h_gpu1 = registry.acquire(model_file, device="cuda:1")
            # Partial CPU offload for remaining layers
            h_cpu = registry.acquire(model_file, device="cpu")

            assert h_gpu0.read_slice(0, 4) == b"GGUF"
            assert h_gpu1.read_slice(0, 4) == b"GGUF"
            assert h_cpu.read_slice(0, 4) == b"GGUF"

            # Record placement plan metadata only (no weight copies)
            (runtime_dir / "placement_plan.json").write_text(
                json.dumps(
                    {
                        "cuda:0": [0, 15],
                        "cuda:1": [16, 27],
                        "cpu": [28, 31],
                    }
                ),
                encoding="utf-8",
            )

            registry.release(h_gpu0)
            registry.release(h_gpu1)
            registry.release(h_cpu)

        assert audit.report is not None
        assert audit.report.ok, f"NoCopyAudit failed under offload: {audit.report}"


def main() -> int:
    test_offload_nocopy()
    print("ATLAS-220_OFFLOAD_NOCOPY_PASS: 0 weight files written to disk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
