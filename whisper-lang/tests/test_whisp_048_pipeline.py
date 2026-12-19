"""WHISP-048: Test semantic analysis pipeline driver (`whisper check`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.pipeline import check_project


def test_semantic_pipeline_valid_and_invalid() -> None:
    valid_files = {
        "math.wh": "fn add(a: int, b: int) -> int:\n    return a + b\n",
        "main.wh": "fn main() -> int:\n    let x = 1\n    return x\n",
    }
    res_ok = check_project(valid_files)
    assert res_ok.ok is True and res_ok.files_checked == 2 and not res_ok.diagnostics

    invalid_files = {
        "bad.wh": "this is not valid whisper syntax\n",
    }
    res_bad = check_project(invalid_files)
    assert res_bad.ok is False and len(res_bad.diagnostics) == 1


if __name__ == "__main__":
    test_semantic_pipeline_valid_and_invalid()
    print("WHISP-048 PASS: Semantic analysis pipeline checked valid and invalid multi-file projects.")
