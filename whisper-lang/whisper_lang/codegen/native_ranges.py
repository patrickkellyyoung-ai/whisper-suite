"""WHISP-260: Native .exe `for i in 0..n` & inclusive `0..=n` ranges."""

from __future__ import annotations

from typing import Optional


def emit_rust_range(
    start: str,
    end: str,
    inclusive: bool = False,
    step: Optional[str] = None,
    reverse: bool = False,
) -> str:
    op = "..=" if inclusive else ".."
    base = f"({start}{op}{end})"
    if reverse:
        base = f"{base}.rev()"
    if step is not None:
        base = f"{base}.step_by({step})"
    return base


def emit_rust_for_range(
    var_name: str,
    start: str,
    end: str,
    body: str,
    inclusive: bool = False,
    step: Optional[str] = None,
    reverse: bool = False,
) -> str:
    rng = emit_rust_range(start, end, inclusive=inclusive, step=step, reverse=reverse)
    return f"for {var_name} in {rng} {{\n    {body}\n}}"
