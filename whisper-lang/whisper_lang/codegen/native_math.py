"""WHISP-246: Native .exe math stdlib (sqrt, sin, cos, pow, abs, min/max)."""

from __future__ import annotations

from typing import List


def emit_math_intrinsic(func_name: str, args: List[str], is_float: bool = True) -> str:
    if func_name in ("sqrt", "sin", "cos") and len(args) == 1:
        return f"({args[0]} as f64).{func_name}()"
    if func_name == "pow" and len(args) == 2:
        if is_float:
            return f"({args[0]} as f64).powf({args[1]} as f64)"
        return f"({args[0]} as i64).pow({args[1]} as u32)"
    if func_name == "abs" and len(args) == 1:
        return f"({args[0]}).abs()"
    if func_name in ("min", "max") and len(args) == 2:
        return f"({args[0]}).{func_name}({args[1]})"
    raise ValueError(f"Unsupported math intrinsic: {func_name}({args})")
