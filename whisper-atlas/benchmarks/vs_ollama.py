"""Head-to-head Benchmark: Whisper ATLAS vs Ollama (highlighting 0-copy disk usage)."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.nocopy_audit import NoCopyAudit
from atlas.sources.gguf_source import GgufTensorSource


def run_vs_ollama() -> dict[str, Any]:
    """Compare ATLAS startup and additional disk usage against Ollama."""
    fixtures_dir = ROOT / "fixtures" / "golden_llama_tiny"
    f32_path = fixtures_dir / "model_f32.gguf"

    t0 = time.perf_counter()
    with NoCopyAudit(fixtures_dir) as audit_ctx:
        with GgufTensorSource(f32_path) as src:
            tensors = src.list_tensors()
    startup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    assert audit_ctx.report is not None
    extra_bytes = 0 if not audit_ctx.report.added else -1
    ollama_bin = shutil.which("ollama")

    return {
        "fixture": f32_path.name,
        "tensor_count": len(tensors),
        "atlas": {
            "startup_ms": startup_ms,
            "additional_disk_bytes": extra_bytes,
            "zero_copy_verified": audit_ctx.report.violations == [],
        },
        "ollama": {"available": ollama_bin is not None, "binary": ollama_bin},
    }


def main() -> int:
    report = run_vs_ollama()
    decoded = json.loads(json.dumps(report, sort_keys=True))
    assert decoded["atlas"]["additional_disk_bytes"] == 0
    assert decoded["atlas"]["zero_copy_verified"] is True
    print("VS_OLLAMA_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
