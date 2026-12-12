"""ATLAS-095: Unknown-architecture graceful rejection test."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.compat import ModelFacts, evaluate
from atlas.interfaces import CompatibilityLevel


def main() -> int:
    facts = ModelFacts(
        model_id="synthetic-mamba-v99",
        format="gguf",
        discovered=True,
        parsed=True,
        architecture="mamba_v99",
        tensor_dtypes=["F32"],
        backend="cpu",
    )
    report = evaluate(
        facts,
        supported_architectures=("llama", "qwen2"),
        supported_dtypes=("F32", "F16", "Q8_0"),
        supported_backends=("cpu", "torch_cuda"),
    )

    assert report.reached == CompatibilityLevel.PARSED, f"Expected PARSED, got {report.reached}"
    assert report.supported is False, "Unknown architecture must not be marked supported"
    reason_text = f"{report.failure_reason} {report.explanation}".lower()
    assert "mamba_v99" in reason_text, f"Expected 'mamba_v99' in reason/explanation, got: {reason_text!r}"

    print(f"ATLAS-095 PASS: mamba_v99 gracefully rejected at {report.reached.name} ({report.failure_reason}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
