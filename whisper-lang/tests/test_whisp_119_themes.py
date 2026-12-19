from pathlib import Path
import shutil
import subprocess


def test_themes_module():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "themes.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "THEMES" in content
    assert "getTheme" in content
    assert "applyTheme" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ THEMES, getTheme, applyTheme }} = require({str(js_path)!r});
if (!THEMES.dark || !THEMES.light) throw new Error("missing dark/light themes");
const custom = getTheme("light", {{ "--accent": "#2563eb" }});
if (custom["--accent"] !== "#2563eb") throw new Error("override failed");
const applied = {{}};
const fakeEl = {{ style: {{ setProperty: (k, v) => {{ applied[k] = v; }} }} }};
applyTheme(fakeEl, "dark");
if (applied["--bg"] !== THEMES.dark["--bg"]) throw new Error("applyTheme failed");
console.log("NODE_OK");
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_themes_module()
    print("WHISP-119_PASS")
