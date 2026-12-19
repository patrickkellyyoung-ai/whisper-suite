"""WHISP-480: Built-in sleek dark/light themes & custom CSS tokens for `whisper serve` QA.

Tests the theme system with dark/light modes and custom CSS tokens.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.web.themes import Theme, ThemeManager, get_theme, set_theme, CSS_TOKENS


def test_theme_creation():
    """Test creating a theme with custom tokens."""
    theme = Theme(
        name="custom",
        tokens={
            "bg": "#1a1a2e",
            "fg": "#eaeaea",
            "accent": "#4a7bd1",
            "border": "#333",
        }
    )
    assert theme.name == "custom"
    assert theme.tokens["bg"] == "#1a1a2e"
    assert theme.tokens["accent"] == "#4a7bd1"


def test_theme_manager_default_themes():
    """Test that default dark and light themes exist."""
    manager = ThemeManager()
    assert "dark" in manager.themes
    assert "light" in manager.themes
    
    dark = manager.themes["dark"]
    light = manager.themes["light"]
    
    assert dark.tokens["bg"] != light.tokens["bg"]
    assert dark.tokens["fg"] != light.tokens["fg"]


def test_theme_switching():
    """Test switching between themes."""
    manager = ThemeManager()
    manager.set_theme("dark")
    assert manager.current_theme.name == "dark"
    
    manager.set_theme("light")
    assert manager.current_theme.name == "light"


def test_custom_theme_registration():
    """Test registering a custom theme."""
    manager = ThemeManager()
    custom = Theme(name="mytheme", tokens={"bg": "#fff", "fg": "#000"})
    manager.register_theme(custom)
    assert "mytheme" in manager.themes
    manager.set_theme("mytheme")
    assert manager.current_theme.name == "mytheme"


def test_css_tokens_output():
    """Test CSS token generation."""
    theme = Theme(name="test", tokens={"bg": "#111", "fg": "#eee", "accent": "#f00"})
    css = theme.to_css()
    assert "--wh-bg: #111;" in css
    assert "--wh-fg: #eee;" in css
    assert "--wh-accent: #f00;" in css


def test_global_theme_functions():
    """Test global theme getter/setter."""
    set_theme("dark")
    assert get_theme().name == "dark"
    set_theme("light")
    assert get_theme().name == "light"


def test_css_tokens_constant():
    """Test CSS_TOKENS constant has expected keys."""
    assert "bg" in CSS_TOKENS
    assert "fg" in CSS_TOKENS
    assert "accent" in CSS_TOKENS
    assert "border" in CSS_TOKENS


if __name__ == "__main__":
    test_theme_creation()
    test_theme_manager_default_themes()
    test_theme_switching()
    test_custom_theme_registration()
    test_css_tokens_output()
    test_global_theme_functions()
    test_css_tokens_constant()
    print("WHISP-480 PASS: Theme system verified (7 tests)")