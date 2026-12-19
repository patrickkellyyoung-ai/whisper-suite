"""APEX2-014 acceptance: persona avatar & badge color generator.

Run: python tests/test_apex2_014_avatar_gen.py   (from whisper_apex root)
"""
from __future__ import annotations

import base64
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.avatar_gen import (  # noqa: E402
    DARK_TEXT,
    INITIALS_FALLBACK,
    LIGHT_TEXT,
    MIN_CONTRAST_RATIO,
    TOKEN,
    badge_colors,
    contrast_ratio,
    generate_avatar,
    generate_palette,
    initials,
    pick_text_color,
    relative_luminance,
)


def test_initials_variants():
    assert initials("Ada Lovelace") == "AL"
    assert initials("Ada Grace Lovelace") == "AL"
    assert initials("Ada Grace Lovelace", max_chars=3) == "AGL"
    assert initials("Mira") == "M"
    assert initials("freida_ops") == "FO"
    assert initials("  jean-luc   picard  ") == "JP"
    assert initials("data.analyst") == "DA"
    assert initials("Élodie Ürlich") == "ÉÜ"
    assert initials("X", max_chars=1) == "X"
    assert initials("Ada Lovelace", max_chars=1) == "A"
    assert initials("") == INITIALS_FALLBACK
    assert initials("   ") == INITIALS_FALLBACK
    assert initials("\t\n") == INITIALS_FALLBACK


def test_contrast_math_and_text_picker():
    assert relative_luminance("#000000") == 0.0
    assert abs(relative_luminance("#ffffff") - 1.0) < 1e-9
    assert abs(contrast_ratio("#000000", "#ffffff") - 21.0) < 1e-6
    assert contrast_ratio("#abc", "#aabbcc") == 1.0
    assert pick_text_color("#000000") == LIGHT_TEXT
    assert pick_text_color("#ffffff") == DARK_TEXT
    assert pick_text_color("#fff") == pick_text_color("#ffffff")
    for bad in ("", "#12", "#zzzzzz", "red"):
        try:
            relative_luminance(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")
    try:
        relative_luminance(123)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-string color")


def test_palette_is_deterministic_and_accessible():
    p1 = generate_palette("sentinel")
    p2 = generate_palette("sentinel")
    assert p1 == p2
    assert p1.persona_id == "sentinel"
    assert 0 <= p1.hue < 360
    assert p1.background.startswith("#") and len(p1.background) == 7
    assert p1.foreground.startswith("#") and len(p1.foreground) == 7
    assert p1.contrast >= MIN_CONTRAST_RATIO
    assert p1.accent_contrast >= MIN_CONTRAST_RATIO
    assert contrast_ratio(p1.background, p1.foreground) >= MIN_CONTRAST_RATIO
    assert contrast_ratio(p1.accent, p1.accent_foreground) >= MIN_CONTRAST_RATIO
    assert contrast_ratio(p1.badge_background, p1.badge_foreground) >= MIN_CONTRAST_RATIO
    assert p1.badge_background == p1.accent
    assert p1.to_dict()["hue"] == p1.hue
    # Leading/trailing whitespace in the id does not change colors.
    assert generate_palette("  sentinel  ") == p1


def test_palette_contrast_for_full_hue_circle():
    # Every generated persona palette, across many ids, must be readable.
    for i in range(120):
        palette = generate_palette(f"persona-{i}")
        assert palette.contrast >= MIN_CONTRAST_RATIO, palette
        assert palette.accent_contrast >= MIN_CONTRAST_RATIO, palette
        assert contrast_ratio(palette.background, palette.foreground) >= MIN_CONTRAST_RATIO
        assert contrast_ratio(palette.accent, palette.accent_foreground) >= MIN_CONTRAST_RATIO


def test_palette_distribution_and_salts():
    hues = {generate_palette(f"agent-{i}").hue for i in range(40)}
    assert len(hues) >= 30  # spread across the hue wheel, not clumped
    base = generate_palette("sentinel")
    other = generate_palette("sentinel", salt="room-2")
    assert (other.hue, other.background, other.accent) != (base.hue, base.background, base.accent)
    # Different personas differ.
    assert generate_palette("alice").background != generate_palette("bob").background or \
        generate_palette("alice").hue != generate_palette("bob").hue


def test_badge_colors_are_deterministic_and_readable():
    b1 = badge_colors("QA")
    b2 = badge_colors("qa")
    assert (b1["background"], b1["foreground"], b1["hue"], b1["contrast"]) == (
        b2["background"], b2["foreground"], b2["hue"], b2["contrast"]
    )
    assert b1["label"] == "QA" and b2["label"] == "qa"
    assert b1["contrast"] >= MIN_CONTRAST_RATIO
    assert contrast_ratio(b1["background"], b1["foreground"]) >= MIN_CONTRAST_RATIO
    assert badge_colors("QA", salt="x")["background"] != b1["background"] or \
        badge_colors("QA", salt="x")["hue"] != b1["hue"]
    assert badge_colors("coder")["background"] != badge_colors("reviewer")["background"] or \
        badge_colors("coder")["hue"] != badge_colors("reviewer")["hue"]
    for bad in ("", "   ", None, 5):
        try:
            badge_colors(bad)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_generate_avatar_shapes_sizes_and_svg_structure():
    circle = generate_avatar("Ada Lovelace", size=64, shape="circle")
    assert circle.initials == "AL" and circle.persona_id == "ada lovelace"
    assert circle.size == 64 and circle.shape == "circle"
    assert "<circle" in circle.svg and 'r="' in circle.svg
    root = ET.fromstring(circle.svg)
    assert root.tag.endswith("svg")
    assert root.attrib["width"] == "64" and root.attrib["height"] == "64"
    assert root.attrib["viewBox"] == "0 0 64 64"
    assert "AL" in circle.svg and circle.palette.background in circle.svg
    assert circle.palette.foreground in circle.svg

    rounded = generate_avatar("Ada Lovelace", size=96, shape="rounded")
    assert '<rect' in rounded.svg and 'rx="' in rounded.svg and 'rx="0"' not in rounded.svg
    square = generate_avatar("Ada Lovelace", size=32, shape="square")
    assert '<rect' in square.svg and 'rx="0"' in square.svg
    assert "persona-badge" not in circle.svg
    # Determinism.
    assert generate_avatar("Ada Lovelace", size=64, shape="circle").svg == circle.svg
    # Custom persona id overrides the derived id.
    custom = generate_avatar("Ada Lovelace", persona_id="architect-01", size=64)
    assert custom.persona_id == "architect-01"
    assert custom.palette == generate_palette("architect-01")


def test_badge_text_rendering_and_colors():
    avatar = generate_avatar("Sentinel", persona_id="sentinel", size=128, shape="circle", badge_text="sec")
    assert 'class="persona-badge"' in avatar.svg
    assert ">SEC<" in avatar.svg
    badge = badge_colors("SEC", salt="sentinel")
    assert avatar.palette.badge_background == badge["background"]
    assert avatar.palette.badge_foreground == badge["foreground"]
    assert avatar.palette.accent_contrast == badge["contrast"]
    assert contrast_ratio(avatar.palette.badge_background, avatar.palette.badge_foreground) >= MIN_CONTRAST_RATIO
    # Whitespace badge text means no badge.
    none_badge = generate_avatar("Sentinel", size=128, badge_text="   ")
    assert "persona-badge" not in none_badge.svg
    # Long badge text is truncated to three uppercase characters.
    long_badge = generate_avatar("Sentinel", size=128, badge_text="reviewer")
    assert ">REV<" in long_badge.svg and "REVIEWER" not in long_badge.svg


def test_svg_escaping_prevents_injection():
    hostile_name = '"><script>alert(1)</script><img src=x onerror=1>'
    avatar = generate_avatar(hostile_name, size=48, badge_text='<b>')
    assert "<script>" not in avatar.svg
    assert "<img" not in avatar.svg
    assert "&lt;script&gt;" in avatar.svg
    assert "<b>" not in avatar.svg
    root = ET.fromstring(avatar.svg)  # still valid XML
    assert root.tag.endswith("svg")
    title = root.find("{http://www.w3.org/2000/svg}title")
    assert title is not None and "<script>" in (title.text or "")
    assert "&" in generate_avatar("Tom & Jerry", size=48).svg


def test_data_uri_roundtrip_and_dict():
    avatar = generate_avatar("Mira", size=72, shape="rounded")
    uri = avatar.data_uri
    prefix = "data:image/svg+xml;base64,"
    assert uri.startswith(prefix)
    decoded = base64.b64decode(uri[len(prefix):]).decode("utf-8")
    assert decoded == avatar.svg
    data = avatar.to_dict()
    assert data["persona_id"] == "mira" and data["initials"] == "M"
    assert data["size"] == 72 and data["shape"] == "rounded"
    assert data["svg"] == avatar.svg and data["data_uri"] == uri
    assert data["palette"]["background"] == avatar.palette.background
    assert "svg" not in avatar.to_dict(include_svg=False)
    hash(avatar)  # frozen dataclass is hashable


def test_empty_and_unicode_display_names():
    blank = generate_avatar("   ", size=32)
    assert blank.display_name == "Unnamed" and blank.initials == "U"
    assert ">U<" in blank.svg
    unicode_avatar = generate_avatar("Élodie Ürlich", size=64)
    assert unicode_avatar.initials == "ÉÜ"
    assert "ÉÜ" in unicode_avatar.svg
    # Whitespace inside names is normalized.
    spaced = generate_avatar("  Ada   Lovelace  ", size=64)
    assert spaced.display_name == "Ada Lovelace"


def test_validation_errors():
    def expect(exc_type, fn):
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"expected {exc_type.__name__}")

    expect(ValueError, lambda: generate_palette(""))
    expect(ValueError, lambda: generate_palette("   "))
    expect(ValueError, lambda: generate_palette(None))  # type: ignore[arg-type]
    expect(ValueError, lambda: generate_palette("x", salt=5))  # type: ignore[arg-type]
    expect(ValueError, lambda: generate_avatar(None))  # type: ignore[arg-type]
    expect(ValueError, lambda: generate_avatar("x", size=7))
    expect(ValueError, lambda: generate_avatar("x", size=2048))
    expect(ValueError, lambda: generate_avatar("x", size="64"))  # type: ignore[arg-type]
    expect(ValueError, lambda: generate_avatar("x", size=True))  # type: ignore[arg-type]
    expect(ValueError, lambda: generate_avatar("x", shape="hexagon"))
    expect(ValueError, lambda: generate_avatar("x", persona_id="   "))
    expect(ValueError, lambda: generate_avatar("x", badge_text=7))  # type: ignore[arg-type]
    expect(ValueError, lambda: generate_avatar("x", salt=7))  # type: ignore[arg-type]
    expect(ValueError, lambda: initials(None))  # type: ignore[arg-type]
    expect(ValueError, lambda: initials("x", max_chars=0))
    expect(ValueError, lambda: initials("x", max_chars=4))
    expect(ValueError, lambda: initials("x", max_chars=True))  # type: ignore[arg-type]


def test_avatar_is_stable_across_calls_and_sizes_scale():
    small = generate_avatar("Freida", persona_id="freida", size=32)
    large = generate_avatar("Freida", persona_id="freida", size=256)
    assert small.palette == large.palette
    assert 'width="32"' in small.svg and 'width="256"' in large.svg
    assert 'font-size="12.8"' in small.svg  # 32 * 0.40
    assert 'font-size="102.4"' in large.svg  # 256 * 0.40


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"APEX2-014 PASS: avatar & badge color generator ({len(tests)} tests)")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
