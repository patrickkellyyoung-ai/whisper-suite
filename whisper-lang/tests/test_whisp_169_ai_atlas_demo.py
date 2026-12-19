"""WHISP-169: Executable test for examples/ai_atlas_demo.wh."""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.interpreter import run_source


def main() -> int:
    demo_path = ROOT / "examples" / "ai_atlas_demo.wh"
    src = demo_path.read_text(encoding="utf-8")
    score = run_source(src)
    assert isinstance(score, float) and abs(score - 0.96) < 1e-6, f"Expected ~0.96, got {score!r}"
    print(f"WHISP-169 PASS: ATLAS cosine_sim = {score:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
