"""WHISP-076: Test Day-1 seamless Python interop (`pyimport` bridge)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.pyimport import execute_wh_with_pyimport


def test_pyimport_math_json_and_numpy() -> None:
    src = """
pyimport math
pyimport json
pyimport numpy as np

fn main() -> str:
    let r = math.sqrt(16)
    let s = np.array([1.0, 2.0, 3.0]).sum().item()
    return json.dumps({"sqrt": r, "sum": s})
"""
    out = execute_wh_with_pyimport(src, "main")
    assert '"sqrt": 4.0' in out and '"sum": 6.0' in out, f"Unexpected output: {out}"


if __name__ == "__main__":
    test_pyimport_math_json_and_numpy()
    print("WHISP-076 PASS: pyimport bridge called real math, json, and numpy from .wh code.")
