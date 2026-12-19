"""Tests for APEX2-107-R2: obsidian dark theme, accent contrast, zero white flash."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.multimodal.theme_v2 import (  # noqa: E402
    ERR_BAD_HEX,
    ERR_LOW_CONTRAST,
    MIN_TEXT_CONTRAST,
    OBSIDIAN,
    ThemeError,
    contrast_ratio,
    css_variables,
    parse_hex,
    preflight_script,
    relative_luminance,
    with_accent,
)


# ---- colour maths -----------------------------------------------------------

def test_white_on_black_is_exactly_21_to_1():
    assert contrast_ratio("#ffffff", "#000000") == pytest.approx(21.0, abs=1e-9)


def test_contrast_is_symmetric():
    assert contrast_ratio("#7aa2f7", "#0b0c10") == pytest.approx(contrast_ratio("#0b0c10", "#7aa2f7"))


def test_identical_colours_are_1_to_1():
    assert contrast_ratio("#123456", "#123456") == pytest.approx(1.0)


def test_known_boundary_767676_passes_and_777777_fails_on_white():
    # Standard WCAG reference: #767676 is the lightest grey that reaches 4.5:1 on white.
    assert contrast_ratio("#767676", "#ffffff") >= 4.5
    assert contrast_ratio("#777777", "#ffffff") < 4.5


def test_relative_luminance_endpoints():
    assert relative_luminance("#000000") == pytest.approx(0.0)
    assert relative_luminance("#ffffff") == pytest.approx(1.0)


@pytest.mark.parametrize("bad", ["fff", "#ggg000", "#12345", "#1234567", "red", None, 123])
def test_bad_hex_is_refused(bad):
    with pytest.raises(ThemeError) as e:
        parse_hex(bad)
    assert e.value.code == ERR_BAD_HEX


def test_parse_hex_is_case_insensitive():
    assert parse_hex("#AbCdEf") == (0xAB, 0xCD, 0xEF)


# ---- the obsidian palette ------------------------------------------------------

def test_obsidian_is_a_valid_theme():
    OBSIDIAN.validate()


def test_obsidian_text_reaches_contrast_minimum():
    assert contrast_ratio(OBSIDIAN.text, OBSIDIAN.background) >= MIN_TEXT_CONTRAST


def test_obsidian_background_is_genuinely_dark():
    assert relative_luminance(OBSIDIAN.background) < 0.01


def test_obsidian_surface_is_distinct_from_background():
    assert OBSIDIAN.surface != OBSIDIAN.background


# ---- custom accents -----------------------------------------------------------

def test_good_accent_is_accepted():
    t = with_accent(OBSIDIAN, "#7dd3fc")
    assert t.accent == "#7dd3fc"
    assert t.name == "obsidian+accent"


def test_low_contrast_accent_is_refused_for_text_use():
    with pytest.raises(ThemeError) as e:
        with_accent(OBSIDIAN, "#1a1b22")  # near-black on near-black
    assert e.value.code == ERR_LOW_CONTRAST


def test_refused_accent_does_not_change_the_original_theme():
    before = OBSIDIAN.accent
    with pytest.raises(ThemeError):
        with_accent(OBSIDIAN, "#1a1b22")
    assert OBSIDIAN.accent == before


def test_malformed_accent_is_refused():
    with pytest.raises(ThemeError) as e:
        with_accent(OBSIDIAN, "blue")
    assert e.value.code == ERR_BAD_HEX


def test_bad_text_colour_fails_validation():
    from dataclasses import replace
    bad = replace(OBSIDIAN, text="#101010")
    with pytest.raises(ThemeError) as e:
        bad.validate()
    assert e.value.code == ERR_LOW_CONTRAST


# ---- CSS output ---------------------------------------------------------------

def test_css_declares_every_token_on_root():
    css = css_variables(OBSIDIAN)
    for var in ("--bg", "--surface", "--text", "--muted", "--accent"):
        assert f"{var}: " in css
    assert ":root {" in css


def test_css_sets_dark_colour_scheme_and_body_background():
    css = css_variables(OBSIDIAN)
    assert "color-scheme: dark" in css
    assert f"html, body {{ background: {OBSIDIAN.background}; }}" in css


def test_css_uses_custom_accent_when_given():
    css = css_variables(with_accent(OBSIDIAN, "#7dd3fc"))
    assert "--accent: #7dd3fc;" in css


def test_css_refuses_an_invalid_theme():
    from dataclasses import replace
    with pytest.raises(ThemeError):
        css_variables(replace(OBSIDIAN, background="nope"))


# ---- zero white flash -------------------------------------------------------------

def test_preflight_script_is_inline_and_runs_in_head_form():
    s = preflight_script(OBSIDIAN)
    assert s.startswith("<script>") and s.endswith("</script>")


def test_preflight_sets_background_before_anything_else_can_paint():
    s = preflight_script(OBSIDIAN)
    assert f"'{OBSIDIAN.background}'" in s or OBSIDIAN.background in s
    assert "documentElement.style.background" in s


def test_preflight_default_is_dark_so_a_fresh_visitor_never_sees_white():
    s = preflight_script(OBSIDIAN)
    assert "var dark=s!=='light'" in s  # anything but an explicit light choice is dark


def test_preflight_reads_saved_choice_from_custom_storage_key():
    s = preflight_script(OBSIDIAN, storage_key="my-key")
    assert '"my-key"' in s


def test_preflight_script_runs_under_node_when_available(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    html_script = preflight_script(OBSIDIAN)
    js = html_script[len("<script>"):-len("</script>")]
    harness = tmp_path / "run.js"
    harness.write_text(
        "const store = {};\n"
        "global.localStorage = { getItem: (k) => store[k] === undefined ? null : store[k] };\n"
        "global.document = { documentElement: { style: {}, setAttribute(k, v) { this[k] = v; } } };\n"
        "store['apex-theme'] = process.argv[2] || null;\n"
        + js + "\n"
        "console.log(document.documentElement.style.background + ' ' + document.documentElement['data-theme']);\n",
        encoding="utf-8")
    res = subprocess.run([node, str(harness), "light"], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().startswith("#ffffff")
    res2 = subprocess.run([node, str(harness)], capture_output=True, text=True, timeout=20)
    assert res2.stdout.strip().startswith(OBSIDIAN.background)
