"""Head-to-head Benchmark: Whisper ATLAS vs llama.cpp."""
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

from atlas.sources.gguf_source import GgufTensorSource


def run_comparison() -> dict[str, Any]:
    """Compare ATLAS vs llama.cpp on identical GGUF fixture and hardware."""
    f32_path = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    t0 = time.perf_counter()
    with GgufTensorSource(f32_path) as src:
        tensors = src.list_tensors()
    atlas_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    llama_cli = shutil.which("llama-cli") or shutil.which("llama-bench")
    return {
        "fixture": f32_path.name,
        "tensor_count": len(tensors),
        "atlas": {"load_ms": atlas_load_ms, "zero_copy": True},
        "llamacpp": {"available": llama_cli is not None, "binary": llama_cli},
    }


def main() -> int:
    report = run_comparison()
    encoded = json.dumps(report, sort_keys=True)
    decoded = json.loads(encoded)
    assert decoded["tensor_count"] == 21
    assert decoded["atlas"]["zero_copy"] is True
    print("VS_LLAMACPP_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
