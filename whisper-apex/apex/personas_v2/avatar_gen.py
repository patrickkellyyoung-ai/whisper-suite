"""Deterministic persona avatar & badge color generator for Whisper APEX v2.0 Studio.

Generates stable, accessible avatar identities from a persona id / display name:

* Deterministic hue/palette derived from SHA-256 of the persona id (same input
  always yields the same colors across sessions and machines).
* WCAG-readable color pairs: foreground text is chosen between light and dark
  and the background lightness is adjusted when needed so every generated pair
  reaches at least 4.5:1 contrast.
* Initials extraction for multi-word, single-word, username-style and unicode
  display names.
* Inline SVG avatars (circle, rounded, square) with an optional badge chip,
  downloadable as a base64 ``data:image/svg+xml`` URI. All user text is
  XML-escaped before embedding.
* Standalone badge color helper for role/tool badges in the Studio UI.

No third-party dependencies; self-testing via ``python avatar_gen.py``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import html
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "Palette",
    "AvatarSpec",
    "INITIALS_FALLBACK",
    "MIN_CONTRAST_RATIO",
    "generate_palette",
    "generate_avatar",
    "badge_colors",
    "initials",
    "contrast_ratio",
    "relative_luminance",
    "pick_text_color",
    "TOKEN",
]

TOKEN = "APEX2_014_AVATAR_GEN_OK"
MIN_CONTRAST_RATIO = 4.5
INITIALS_FALLBACK = "?"
LIGHT_TEXT = "#ffffff"
DARK_TEXT = "#111827"
SHAPES = ("circle", "rounded", "square")
MIN_SIZE = 8
MAX_SIZE = 1024
_FONT_STACK = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
_TOKEN_SPLIT = re.compile(r"[\s._\-/]+")


# --------------------------------------------------------------------- colors
def _parse_hex(color: str) -> Tuple[int, int, int]:
    if not isinstance(color, str):
        raise ValueError("color must be a hex string")
    text = color.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise ValueError(f"invalid hex color: {color!r}")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _channel_to_linear(value: int) -> float:
    srgb = value / 255.0
    if srgb <= 0.04045:
        return srgb / 12.92
    return ((srgb + 0.055) / 1.055) ** 2.4


def relative_luminance(color: str) -> float:
    """WCAG 2.x relative luminance for a hex color (0.0 black .. 1.0 white)."""
    r, g, b = _parse_hex(color)
    return (
        0.2126 * _channel_to_linear(r)
        + 0.7152 * _channel_to_linear(g)
        + 0.0722 * _channel_to_linear(b)
    )


def contrast_ratio(color_a: str, color_b: str) -> float:
    """WCAG 2.x contrast ratio between two hex colors (1.0 .. 21.0)."""
    lum_a = relative_luminance(color_a)
    lum_b = relative_luminance(color_b)
    lighter, darker = max(lum_a, lum_b), min(lum_a, lum_b)
    return (lighter + 0.05) / (darker + 0.05)


def pick_text_color(
    background: str,
    light: str = LIGHT_TEXT,
    dark: str = DARK_TEXT,
) -> str:
    """Return whichever of ``light``/``dark`` reads better on ``background``."""
    return light if contrast_ratio(background, light) >= contrast_ratio(background, dark) else dark


def _hsl_to_hex(hue: float, saturation: float, lightness: float) -> str:
    """Convert HSL (hue degrees, saturation/lightness 0..1) to ``#rrggbb``."""
    h = float(hue) % 360.0 / 360.0
    s = max(0.0, min(1.0, float(saturation)))
    l = max(0.0, min(1.0, float(lightness)))

    def hue_to_rgb(p: float, q: float, t: float) -> float:
        t %= 1.0
        if t < 1.0 / 6.0:
            return p + (q - p) * 6.0 * t
        if t < 0.5:
            return q
        if t < 2.0 / 3.0:
            return p + (q - p) * (2.0 / 3.0 - t) * 6.0
        return p

    if s == 0.0:
        r = g = b = l
    else:
        q = l * (1.0 + s) if l < 0.5 else l + s - l * s
        p = 2.0 * l - q
        r = hue_to_rgb(p, q, h + 1.0 / 3.0)
        g = hue_to_rgb(p, q, h)
        b = hue_to_rgb(p, q, h - 1.0 / 3.0)
    return "#{:02x}{:02x}{:02x}".format(
        int(round(r * 255)), int(round(g * 255)), int(round(b * 255))
    )


def _readable_pair(
    hue: float,
    saturation: float,
    base_lightness: float,
    min_contrast: float = MIN_CONTRAST_RATIO,
) -> Tuple[str, str, float]:
    """Find a background/foreground pair near ``base_lightness`` with contrast.

    Searches lightness values by distance from the base until the best text
    color reaches the target contrast. Falls back to black/white if no candidate
    in range satisfies it (practically unreachable, kept for safety).
    """
    offsets = [0.0]
    for step in range(1, 16):
        delta = step * 0.04
        offsets.extend([-delta, delta])
    checked: List[float] = []
    for offset in offsets:
        l = base_lightness + offset
        if l < 0.16 or l > 0.94:
            continue
        candidate = round(l, 4)
        if candidate in checked:
            continue
        checked.append(candidate)
        bg = _hsl_to_hex(hue, saturation, candidate)
        fg = pick_text_color(bg)
        ratio = contrast_ratio(bg, fg)
        if ratio >= min_contrast:
            return bg, fg, ratio
    # Guaranteed contrast fallback: black background with white text (21:1).
    return "#000000", LIGHT_TEXT, contrast_ratio("#000000", LIGHT_TEXT)


# -------------------------------------------------------------------- palette
@dataclass(frozen=True)
class Palette:
    """Stable persona color scheme with accessible text colors."""

    persona_id: str
    hue: int
    background: str
    foreground: str
    accent: str
    accent_foreground: str
    badge_background: str
    badge_foreground: str
    border: str
    contrast: float
    accent_contrast: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "hue": self.hue,
            "background": self.background,
            "foreground": self.foreground,
            "accent": self.accent,
            "accent_foreground": self.accent_foreground,
            "badge_background": self.badge_background,
            "badge_foreground": self.badge_foreground,
            "border": self.border,
            "contrast": round(self.contrast, 2),
            "accent_contrast": round(self.accent_contrast, 2),
        }


def _seed_digest(seed: str) -> bytes:
    return hashlib.sha256(seed.encode("utf-8")).digest()


def _clean_persona_id(persona_id: Any) -> str:
    if not isinstance(persona_id, str):
        raise ValueError("persona_id must be a non-empty string")
    cleaned = persona_id.strip()
    if not cleaned:
        raise ValueError("persona_id must be a non-empty string")
    return cleaned


def generate_palette(persona_id: str, salt: str = "") -> Palette:
    """Derive a deterministic, accessible palette for ``persona_id``."""
    pid = _clean_persona_id(persona_id)
    if not isinstance(salt, str):
        raise ValueError("salt must be a string")
    digest = _seed_digest(f"{pid}|{salt}")
    hue = int.from_bytes(digest[0:4], "big") % 360
    accent_shift = 24 + int.from_bytes(digest[4:6], "big") % 40
    accent_hue = (hue + accent_shift) % 360
    saturation = 0.54 + (digest[6] / 255.0) * 0.18  # 0.54 .. 0.72

    background, foreground, bg_contrast = _readable_pair(hue, saturation, 0.42)
    accent, accent_foreground, accent_contrast = _readable_pair(accent_hue, min(0.85, saturation + 0.12), 0.48)
    border = _hsl_to_hex(hue, saturation, 0.28)

    return Palette(
        persona_id=pid,
        hue=hue,
        background=background,
        foreground=foreground,
        accent=accent,
        accent_foreground=accent_foreground,
        badge_background=accent,
        badge_foreground=accent_foreground,
        border=border,
        contrast=bg_contrast,
        accent_contrast=accent_contrast,
    )


def badge_colors(label: str, salt: str = "") -> Dict[str, Any]:
    """Deterministic background/foreground colors for a role or tool badge."""
    if not isinstance(label, str):
        raise ValueError("label must be a non-empty string")
    text = label.strip()
    if not text:
        raise ValueError("label must be a non-empty string")
    if not isinstance(salt, str):
        raise ValueError("salt must be a string")
    digest = _seed_digest(f"badge|{text.lower()}|{salt}")
    hue = int.from_bytes(digest[0:4], "big") % 360
    saturation = 0.60 + (digest[4] / 255.0) * 0.20
    background, foreground, ratio = _readable_pair(hue, saturation, 0.45)
    return {
        "label": text,
        "hue": hue,
        "background": background,
        "foreground": foreground,
        "contrast": round(ratio, 2),
    }


# ------------------------------------------------------------------- initials
def initials(display_name: Any, max_chars: int = 2) -> str:
    """Extract 1-3 uppercase initials from a display name.

    Multi-token names keep the first letter of the first and last token
    ("Ada Lovelace" -> "AL", "freida_ops" -> "FO"). A single token keeps its
    first letter ("Mira" -> "M"). Empty/whitespace names return "?".
    """
    if not isinstance(display_name, str):
        raise ValueError("display_name must be a string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or not (1 <= max_chars <= 3):
        raise ValueError("max_chars must be an integer between 1 and 3")
    tokens = [tok for tok in _TOKEN_SPLIT.split(display_name.strip()) if tok]
    if not tokens:
        return INITIALS_FALLBACK
    if len(tokens) == 1:
        letters = [tokens[0][0]]
    else:
        letters = [tokens[0][0], tokens[-1][0]]
        if max_chars == 3 and len(tokens) >= 3:
            letters = [tokens[0][0], tokens[1][0], tokens[-1][0]]
    return "".join(ch.upper() for ch in letters[:max_chars])


# ------------------------------------------------------------------------ SVG
def _fmt(value: float) -> str:
    """Format a coordinate compactly and deterministically."""
    rounded = round(float(value), 2)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def _clean_badge_text(badge_text: Optional[str]) -> Optional[str]:
    if badge_text is None:
        return None
    if not isinstance(badge_text, str):
        raise ValueError("badge_text must be a string or None")
    cleaned = " ".join(badge_text.strip().split())
    if not cleaned:
        return None
    return cleaned[:3].upper()


def _build_svg(name_label: str, initials_text: str, palette: Palette, size: int, shape: str, badge_text: Optional[str]) -> str:
    stroke = max(1.0, size * 0.035)
    safe_label = html.escape(name_label, quote=True)
    safe_initials = html.escape(initials_text, quote=True)
    font_size = _fmt(size * 0.40)
    cx = cy = size / 2.0

    if shape == "circle":
        radius = size / 2.0 - stroke / 2.0
        body = (
            f'<circle cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="{_fmt(radius)}" '
            f'fill="{palette.background}" stroke="{palette.border}" stroke-width="{_fmt(stroke)}"/>'
        )
    else:
        inset = stroke / 2.0
        side = size - stroke
        rx = size * 0.22 if shape == "rounded" else 0.0
        body = (
            f'<rect x="{_fmt(inset)}" y="{_fmt(inset)}" width="{_fmt(side)}" height="{_fmt(side)}" '
            f'rx="{_fmt(rx)}" ry="{_fmt(rx)}" fill="{palette.background}" '
            f'stroke="{palette.border}" stroke-width="{_fmt(stroke)}"/>'
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}" role="img" aria-label="{safe_label} avatar">',
        f"<title>{safe_label}</title>",
        body,
        f'<text x="50%" y="50%" dy="0.35em" text-anchor="middle" '
        f'font-family="{_FONT_STACK}" font-size="{font_size}" font-weight="700" '
        f'fill="{palette.foreground}">{safe_initials}</text>',
    ]

    if badge_text:
        badge_r = size * 0.27
        badge_cx = size - badge_r - stroke * 0.4
        badge_cy = size - badge_r - stroke * 0.4
        badge_font = _fmt(size * 0.24 if len(badge_text) <= 2 else size * 0.18)
        parts.append(
            f'<g class="persona-badge">'
            f'<circle cx="{_fmt(badge_cx)}" cy="{_fmt(badge_cy)}" r="{_fmt(badge_r)}" '
            f'fill="{palette.badge_background}" stroke="{palette.border}" stroke-width="{_fmt(max(0.75, stroke * 0.6))}"/>'
            f'<text x="{_fmt(badge_cx)}" y="{_fmt(badge_cy)}" dy="0.35em" text-anchor="middle" '
            f'font-family="{_FONT_STACK}" font-size="{badge_font}" font-weight="700" '
            f'fill="{palette.badge_foreground}">{html.escape(badge_text, quote=True)}</text>'
            f"</g>"
        )

    parts.append("</svg>")
    return "".join(parts)


@dataclass(frozen=True)
class AvatarSpec:
    """Generated avatar identity for a persona."""

    persona_id: str
    display_name: str
    initials: str
    size: int
    shape: str
    palette: Palette
    svg: str

    @property
    def data_uri(self) -> str:
        encoded = base64.b64encode(self.svg.encode("utf-8")).decode("ascii")
        return f"data:image/svg+xml;base64,{encoded}"

    def to_dict(self, include_svg: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "persona_id": self.persona_id,
            "display_name": self.display_name,
            "initials": self.initials,
            "size": self.size,
            "shape": self.shape,
            "palette": self.palette.to_dict(),
            "data_uri": self.data_uri,
        }
        if include_svg:
            data["svg"] = self.svg
        return data


def generate_avatar(
    display_name: str,
    *,
    persona_id: Optional[str] = None,
    size: int = 64,
    shape: str = "circle",
    salt: str = "",
    badge_text: Optional[str] = None,
) -> AvatarSpec:
    """Build a complete deterministic avatar for ``display_name``."""
    if not isinstance(display_name, str):
        raise ValueError("display_name must be a string")
    cleaned_name = " ".join(display_name.strip().split()) or "Unnamed"
    pid = _clean_persona_id(persona_id) if persona_id is not None else cleaned_name.lower()
    if isinstance(size, bool) or not isinstance(size, int) or not (MIN_SIZE <= size <= MAX_SIZE):
        raise ValueError(f"size must be an integer between {MIN_SIZE} and {MAX_SIZE}")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {', '.join(SHAPES)}")
    if not isinstance(salt, str):
        raise ValueError("salt must be a string")
    badge = _clean_badge_text(badge_text)

    palette = generate_palette(pid, salt=salt)
    if badge:
        badge_col = badge_colors(badge, salt=salt or pid)
        palette = Palette(
            persona_id=palette.persona_id,
            hue=palette.hue,
            background=palette.background,
            foreground=palette.foreground,
            accent=palette.accent,
            accent_foreground=palette.accent_foreground,
            badge_background=badge_col["background"],
            badge_foreground=badge_col["foreground"],
            border=palette.border,
            contrast=palette.contrast,
            accent_contrast=badge_col["contrast"],
        )

    initials_text = initials(cleaned_name)
    svg = _build_svg(cleaned_name, initials_text, palette, size, shape, badge)
    return AvatarSpec(
        persona_id=pid,
        display_name=cleaned_name,
        initials=initials_text,
        size=size,
        shape=shape,
        palette=palette,
        svg=svg,
    )


# ----------------------------------------------------------------- self-test
def _self_test() -> int:
    checks = 0

    def expect(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    expect(initials("Ada Lovelace") == "AL", "two-word initials")
    expect(initials("Mira") == "M", "single-word initials")
    expect(initials("freida_ops") == "FO", "separator initials")
    expect(initials("   ") == INITIALS_FALLBACK, "blank initials fallback")
    expect(initials("Ada Grace Lovelace", max_chars=3) == "AGL", "three initials")

    p1 = generate_palette("sentinel")
    p2 = generate_palette("sentinel")
    expect(p1 == p2, "palette determinism")
    expect(p1.contrast >= MIN_CONTRAST_RATIO, "background contrast >= 4.5")
    expect(p1.accent_contrast >= MIN_CONTRAST_RATIO, "accent contrast >= 4.5")
    expect(p1.background != generate_palette("sentinel", salt="v2").background or p1.hue != generate_palette("sentinel", salt="v2").hue, "salt changes palette")

    for hue in range(0, 360, 7):
        bg, fg, ratio = _readable_pair(hue, 0.68, 0.44)
        expect(ratio >= MIN_CONTRAST_RATIO, f"readable pair for hue {hue}")
        expect(contrast_ratio(bg, fg) >= MIN_CONTRAST_RATIO, f"pair consistency for hue {hue}")

    badge = badge_colors("QA")
    expect(
        badge["background"] == badge_colors("qa")["background"]
        and badge["foreground"] == badge_colors("qa")["foreground"],
        "badge case-insensitive determinism",
    )
    expect(badge["contrast"] >= MIN_CONTRAST_RATIO, "badge contrast")

    avatar = generate_avatar("Ada Lovelace", size=96, shape="rounded", badge_text="dev")
    expect(avatar.initials == "AL" and avatar.size == 96 and avatar.shape == "rounded", "avatar metadata")
    expect(avatar.svg.startswith("<svg ") and avatar.svg.endswith("</svg>"), "svg envelope")
    expect('class="persona-badge"' in avatar.svg and ">DEV<" in avatar.svg, "badge rendered")
    expect(avatar.data_uri.startswith("data:image/svg+xml;base64,"), "data uri prefix")
    expect(generate_avatar("Ada Lovelace", size=96, shape="rounded", badge_text="dev").svg == avatar.svg, "avatar determinism")

    evil = generate_avatar('"><script>alert(1)</script>', size=48)
    expect("<script>" not in evil.svg and "&lt;script&gt;" in evil.svg, "xml escaping")

    print(f"APEX2-014 self-test PASS ({checks} checks)")
    print(TOKEN)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(argv if argv is not None else [])
    if not args:
        return _self_test()
    import json
    import sys

    display_name = " ".join(args)
    spec = generate_avatar(display_name)
    sys.stdout.write(json.dumps(spec.to_dict(include_svg=True), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
