"""WHISP-508: JS codegen for `async`/`await`, `fetch` & promises."""

from __future__ import annotations

from typing import List


def emit_js_async_fn(name: str, params: List[str], body_lines: List[str]) -> str:
    params_str = ", ".join(params)
    body = "\n  ".join(body_lines)
    return f"async function {name}({params_str}) {{\n  {body}\n}}"


def emit_js_await(expr: str) -> str:
    return f"(await {expr})"


def emit_js_fetch_json(url_expr: str, method: str = "GET", body_expr: str | None = None) -> str:
    if body_expr is None:
        return f'(await (await fetch({url_expr}, {{ method: "{method}" }})).json())'
    return (
        f'(await (await fetch({url_expr}, {{ method: "{method}", '
        f'headers: {{ "Content-Type": "application/json" }}, '
        f'body: JSON.stringify({body_expr}) }})).json())'
    )
