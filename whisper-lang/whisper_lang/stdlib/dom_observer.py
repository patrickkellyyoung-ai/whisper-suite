"""WHISP-517: DOM MutationObserver helper (`dom.on_appear(selector, fn)`)."""

from __future__ import annotations

import json


def emit_on_appear_js(selector: str, callback_name: str) -> str:
    sel_json = json.dumps(selector)
    return (
        f"(function() {{\n"
        f"  const sel = {sel_json};\n"
        f"  const seen = new WeakSet();\n"
        f"  const scan = () => {{\n"
        f"    for (const el of document.querySelectorAll(sel)) {{\n"
        f"      if (!seen.has(el)) {{ seen.add(el); {callback_name}(el); }}\n"
        f"    }}\n"
        f"  }};\n"
        f"  const obs = new MutationObserver(scan);\n"
        f"  obs.observe(document.documentElement, {{ childList: true, subtree: true }});\n"
        f"  scan();\n"
        f"  return obs;\n"
        f"}})()"
    )
