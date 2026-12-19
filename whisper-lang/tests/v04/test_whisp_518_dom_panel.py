"""WHISP-518 acceptance tests for generated userscript panels."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dom_panel import emit_panel_js, panel  # noqa: E402


def _config(source: str):
    payload = re.search(r"\}\)\((\{.*\})\)$", source, re.S)
    assert payload, "generated expression must end in a serialized config"
    return json.loads(payload.group(1))


def test_emits_safe_panel_and_functional_controls():
    src = panel("<Admin>", [
        {"type": "text", "value": "A < B"},
        {"type": "input", "id": "query", "label": "Query", "value": "fox"},
        {"type": "checkbox", "id": "enabled", "label": "Enabled", "checked": True},
        {"type": "button", "label": "Go", "action": "doSearch"},
        {"type": "link", "label": "Docs", "href": "https://example.org"},
    ])
    config = _config(src)
    assert config["title"] == "<Admin>" and config["widgets"][1]["id"] == "query"
    assert "document.createElement('section')" in src
    assert "role', 'dialog'" in src and "aria-label" in src
    assert "textContent = w.label ?? w.value" in src
    assert "root.remove()" in src and "setValue" in src and "setTitle" in src
    assert "noopener noreferrer" in src


def test_payload_json_escapes_script_breakout():
    src = emit_panel_js("</script><script>alert(1)</script>", [
        {"type": "text", "value": "</script>\u2028"}], panel_id="x\";evil()")
    assert "</script>" not in src
    cfg = _config(src)
    assert "</script>" in cfg["title"] and cfg["panelId"] == 'x";evil()'


def test_rejects_invalid_widget_data():
    cases = [
        ("not a list", TypeError),
        (["bad"], TypeError),
        ([{"type": "unknown"}], ValueError),
        ([{"type": "input", "id": "x"}, {"type": "text", "id": "x"}], ValueError),
        ([{"type": "link", "href": "javascript:alert(1)"}], ValueError),
    ]
    for widgets, error in cases:
        try:
            panel("x", widgets)
        except error:
            pass
        else:
            raise AssertionError(f"expected {error.__name__} for {widgets!r}")


def test_generated_javascript_parses_when_node_available():
    node = shutil.which("node")
    if node:
        src = panel("Tools", [{"type": "text", "value": "ok"},
                               {"type": "button", "action": "run"}])
        result = subprocess.run([node, "--check", "--input-type=commonjs"],
                                input=src, text=True, capture_output=True, check=False)
        assert result.returncode == 0, result.stderr


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-518 PASS: generated panel userscript ({len(tests)} tests)")
    print("WHISP518_DOM_PANEL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
