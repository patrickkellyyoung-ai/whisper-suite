"""WHISP-638: WASM browser JS glue & HTML runner generator (`whisper ship --wasm`)."""

from __future__ import annotations

import html


def generate_wasm_js_glue(wasm_filename: str = "app.wasm") -> str:
    return (
        f'export async function runWhisperWasm(url = "{wasm_filename}") {{\n'
        "  const resp = await fetch(url);\n"
        "  const bytes = await resp.arrayBuffer();\n"
        "  const { instance } = await WebAssembly.instantiate(bytes, {\n"
        "    env: { log_i64: (v) => console.log(v) }\n"
        "  });\n"
        "  return instance.exports.main ? instance.exports.main() : 0;\n"
        "}\n"
    )


def generate_wasm_html_runner(title: str = "Whisper WASM App", js_path: str = "./glue.js") -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        f"<head><meta charset=\"UTF-8\"><title>{html.escape(title)}</title></head>\n"
        "<body>\n"
        '  <div id="app">Running Whisper WASM...</div>\n'
        '  <script type="module">\n'
        f'    import {{ runWhisperWasm }} from "{html.escape(js_path)}";\n'
        '    runWhisperWasm().then((code) => { document.getElementById("app").textContent = "Exit: " + code; });\n'
        "  </script>\n"
        "</body>\n"
        "</html>\n"
    )
