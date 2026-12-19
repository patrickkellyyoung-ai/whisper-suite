"""WHISP-552: Responsive mobile + desktop layout breakpoints."""

from __future__ import annotations

from typing import Dict


BREAKPOINTS: Dict[str, int] = {
    "mobile": 640,
    "tablet": 768,
    "desktop": 1024,
    "wide": 1280,
}


def resolve_breakpoint(width_px: int) -> str:
    if width_px < BREAKPOINTS["mobile"]:
        return "mobile"
    if width_px < BREAKPOINTS["desktop"]:
        return "tablet"
    if width_px < BREAKPOINTS["wide"]:
        return "desktop"
    return "wide"


def emit_responsive_css() -> str:
    return (
        f"@media (max-width: {BREAKPOINTS['mobile']}px) {{ .wh-grid {{ grid-template-columns: 1fr; }} }}\n"
        f"@media (min-width: {BREAKPOINTS['desktop']}px) {{ .wh-grid {{ grid-template-columns: 240px 1fr; }} }}\n"
    )
