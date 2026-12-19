"""Accessible code editor and live syntax-highlighted preview for Whisper web apps."""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_KEYWORDS = {
    "whisper": "async await break continue else elif enum false for fn from if import in let match none pub return struct true var while",
    "python": "and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield",
    "javascript": "async await break case catch class const continue debugger default delete do else export extends false finally for from function if import in instanceof let new null return static super switch this throw true try typeof var void while yield",
    "rust": "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while",
    "json": "true false null",
}
_LANGUAGES = frozenset((*_KEYWORDS, "text"))
_TOKEN_RE = re.compile(
    r"(?P<comment>\#[^\n]*|//[^\n]*|/\*[\s\S]*?\*/)|"
    r"(?P<string>'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")|"
    r"(?P<number>\b(?:0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b)|"
    r"(?P<identifier>\b[A-Za-z_][A-Za-z0-9_]*\b)|"
    r"(?P<operator>==|!=|<=|>=|->|=>|\+=|-=|\*=|/=|&&|\|\||[+*/%<>=!&|^~-])"
)


def _highlight(source: str, language: str) -> str:
    """Return escaped HTML with token classes; input text is never trusted as markup."""
    if language == "text":
        return html.escape(source)
    keywords = set(_KEYWORDS[language].split())
    pieces: list[str] = []
    cursor = 0
    for match in _TOKEN_RE.finditer(source):
        pieces.append(html.escape(source[cursor:match.start()]))
        token = match.group(0)
        kind = match.lastgroup
        if kind == "identifier" and token in keywords:
            kind = "keyword"
        escaped = html.escape(token)
        pieces.append(f'<span class="wh-code-{kind}">{escaped}</span>' if kind else escaped)
        cursor = match.end()
    pieces.append(html.escape(source[cursor:]))
    return "".join(pieces)


def code_editor(
    source: str = "",
    *,
    widget_id: str = "code-editor",
    language: str = "whisper",
    read_only: bool = False,
    line_numbers: bool = True,
    title: str = "",
) -> str:
    """Render an editable source area with escaped, live-highlighted preview.

    The textarea is the accessible editing surface. A preview beside it updates
    on input and uses a small built-in tokenizer; no network assets are loaded.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(widget_id, str) or not widget_id.strip():
        raise ValueError("widget_id must be a non-empty string")
    if language not in _LANGUAGES:
        raise ValueError(f"language must be one of {sorted(_LANGUAGES)}")
    wid = widget_id.strip()
    esc_id = html.escape(wid, quote=True)
    esc_title = html.escape(title)
    esc_source = html.escape(source)
    readonly_attr = " readonly" if read_only else ""
    line_count = max(1, source.count("\n") + (0 if source.endswith("\n") else 1))
    numbers = "\n".join(str(i) for i in range(1, line_count + 1))
    number_markup = (
        f'<pre class="wh-code-lines" data-for="{esc_id}" aria-hidden="true">{numbers}</pre>'
        if line_numbers else ""
    )
    title_markup = f'<label class="wh-code-title" for="{esc_id}-input">{esc_title}</label>' if title else ""

    # Embed safe JSON literals, escaping '<' so user code cannot close the script.
    js_id = _json_literal(wid)
    js_language = _json_literal(language)
    js_keywords = _json_literal(sorted(_KEYWORDS.get(language, "").split()))
    widget_class = "wh-code-widget" if line_numbers else "wh-code-widget no-line-numbers"
    columns = "auto minmax(0,1fr) minmax(0,1fr)" if line_numbers else "minmax(0,1fr) minmax(0,1fr)"
    editor_column = "2" if line_numbers else "1"
    preview_column = "3" if line_numbers else "2"
    return (
        f'<section id="{esc_id}" class="{widget_class}" data-wh-widget="code" '
        f'data-language="{html.escape(language, quote=True)}">{title_markup}'
        f'<div class="wh-code-panes">{number_markup}'
        f'<textarea id="{esc_id}-input" class="wh-code-input" aria-label="{esc_title or "Code editor"}" '
        f'spellcheck="false" autocapitalize="off" autocomplete="off"{readonly_attr}>{esc_source}</textarea>'
        f'<pre class="wh-code-preview" aria-label="Syntax highlighted {html.escape(language)} source" '
        f'aria-live="off"><code>{_highlight(source, language)}</code></pre></div>'
        f'<style>.wh-code-widget{{font:14px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:#e6edf3;background:#0d1117;border:1px solid #30363d;border-radius:8px;overflow:hidden}}'
        f'.wh-code-title{{display:block;padding:8px 12px;border-bottom:1px solid #30363d;font:600 13px system-ui}}'
        f'.wh-code-panes{{display:grid;grid-template-columns:{columns};min-height:8em;overflow:auto}}'
        f'.wh-code-lines,.wh-code-input,.wh-code-preview{{box-sizing:border-box;margin:0;padding:12px;border:0;font:inherit;line-height:1.5;white-space:pre;tab-size:4}}'
        f'.wh-code-lines{{color:#6e7681;text-align:right;user-select:none;background:#0d1117}}'
        f'.wh-code-input{{grid-column:{editor_column};resize:vertical;min-width:18em;min-height:8em;color:#e6edf3;background:#161b22;outline:none}}'
        f'.wh-code-input:focus{{box-shadow:inset 0 0 0 2px #388bfd}}'
        f'.wh-code-preview{{grid-column:{preview_column};min-width:18em;min-height:8em;border-left:1px solid #30363d;overflow:auto}}'
        f'.wh-code-keyword{{color:#ff7b72}}.wh-code-string{{color:#a5d6ff}}.wh-code-number{{color:#79c0ff}}'
        f'.wh-code-comment{{color:#8b949e}}.wh-code-operator{{color:#ff7b72}}.wh-code-identifier{{color:#e6edf3}}</style>'
        f'<script>(()=>{{const id={js_id},lang={js_language},kw=new Set({js_keywords});'
        f'const root=document.getElementById(id),input=document.getElementById(id+"-input");'
        f'const code=root.querySelector(".wh-code-preview code"),nums=root.querySelector(".wh-code-lines");'
        f'const esc=s=>s.split("&").join("&amp;").split("<").join("&lt;").split(">").join("&gt;");'
        f'const rx=/(#[^\\n]*|\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/)|(\'(?:\\\\.|[^\'\\\\])*\'|"(?:\\\\.|[^"\\\\])*")|(\\b(?:0[xX][0-9a-fA-F]+|\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\b)|(\\b[A-Za-z_][A-Za-z0-9_]*\\b)|(==|!=|<=|>=|->|=>|\\+=|-=|\\*=|\\/=|&&|\\|\\||[+*/%<>=!&|^~-])/g;'
        f'function render(){{if(lang==="text"){{code.textContent=input.value}}else{{let out="",last=0,m;rx.lastIndex=0;while((m=rx.exec(input.value))){{out+=esc(input.value.slice(last,m.index));let k=m[1]?"comment":m[2]?"string":m[3]?"number":m[4]?(kw.has(m[4])?"keyword":"identifier"):"operator";out+="<span class=\\"wh-code-"+k+"\\">"+esc(m[0])+"</span>";last=rx.lastIndex}}out+=esc(input.value.slice(last));code.innerHTML=out}}if(nums)nums.textContent=Array.from({{length:Math.max(1,input.value.split("\\n").length)}},(_,i)=>i+1).join("\\n")}}'
        f'if(input&&!input.readOnly)input.addEventListener("input",render);}})();</script></section>'
    )


def _json_literal(value: object) -> str:
    import json
    return json.dumps(value, ensure_ascii=True).replace("<", "\\u003c")


def main() -> int:
    rendered = code_editor('fn main() { return "hello" }', widget_id="smoke-code")
    if ('data-wh-widget="code"' not in rendered
            or 'class="wh-code-input"' not in rendered
            or 'class="wh-code-keyword"' not in rendered):
        raise SystemExit("code editor smoke failed")
    print("WHISP485_CODE_WIDGET_OK: editor, preview and safe highlighting rendered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
