"""WHISP-500: built-in ATLAS model picker & streaming chat component.

``web.atlas_chat`` renders a self-contained chat widget (model
dropdown populated from the ATLAS server's ``/api/models``, message
log, prompt input) whose JavaScript streams completions token-by-
token via ``fetch`` + ``ReadableStream`` SSE parsing. Model output is
always inserted with ``textContent`` — never ``innerHTML`` — so a
model cannot inject markup into the page. The Python side mirrors the
same SSE grammar in :func:`parse_sse_stream`/:func:`stream_chat`
(usable headless, and unit-testable with a fake opener), and
:func:`render_model_options` produces server-side ``<option>`` HTML
with full escaping for templates that render the picker server-side.
"""
from __future__ import annotations

import html
import json
import urllib.request
from dataclasses import dataclass


class AtlasChatError(ValueError):
    pass


@dataclass(frozen=True)
class AtlasChatConfig:
    base_url: str = "http://127.0.0.1:11435"
    title: str = "ATLAS Chat"
    default_model: str = ""
    placeholder: str = "Message ATLAS…"

    def __post_init__(self):
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))


# --------------------------------------------------------------------------
# Python-side streaming client (SSE grammar shared with the JS widget)
# --------------------------------------------------------------------------

def parse_sse_stream(chunks):
    """Yield assistant text deltas from an SSE/NDJSON byte-chunk iterable.

    Handles ``data: {...}`` lines (OpenAI-style ``choices[0].delta``
    or ``message.content``), ``data: [DONE]`` termination, blank-line
    separators, and chunks split mid-line. Malformed lines are
    skipped rather than raising mid-stream.
    """
    buffer = b""
    done = False

    def handle_line(line: bytes):
        nonlocal done
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            return None
        if text.startswith("data:"):
            text = text[len("data:"):].strip()
        if text == "[DONE]":
            done = True
            return None
        try:
            payload = json.loads(text)
        except (ValueError, TypeError):
            return None
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if choices:
            first = choices[0] if isinstance(choices, list) and choices else {}
            delta = first.get("delta") or {}
            if isinstance(delta, dict) and delta.get("content"):
                return str(delta["content"])
            message = first.get("message") or {}
            if isinstance(message, dict) and message.get("content"):
                return str(message["content"])
            if isinstance(first.get("text"), str):
                return first["text"]
        return None

    for chunk in chunks:
        if done:
            break
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            delta = handle_line(line)
            if delta:
                yield delta
            if done:
                break
    if buffer.strip() and not done:
        delta = handle_line(buffer)
        if delta:
            yield delta


def stream_chat(base_url: str, model: str, messages,
                *, timeout: float = 60.0, opener=None):
    """Yield streamed reply deltas from an ATLAS chat endpoint.

    ``opener(url, data, timeout)`` must return a context-manager
    response iterable of byte chunks (defaults to ``urlopen``); tests
    inject fakes, so no server is needed to exercise the parser.
    """
    if not model:
        raise AtlasChatError("model must be a non-empty string")
    payload = json.dumps({
        "model": model,
        "messages": list(messages),
        "stream": True,
    }).encode("utf-8")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    open_fn = opener or (lambda u, data, timeout=None: urllib.request.urlopen(
        urllib.request.Request(
            u, data=data,
            headers={"Content-Type": "application/json"}, method="POST"),
        timeout=timeout))
    with open_fn(url, payload, timeout) as response:
        yield from parse_sse_stream(response)


def collect_chat(base_url: str, model: str, messages, **kw) -> str:
    return "".join(stream_chat(base_url, model, messages, **kw))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def render_model_options(models, selected: str = "") -> str:
    """Server-side ``<option>`` list for the picker (fully escaped)."""
    lines = []
    for model in models:
        if isinstance(model, dict):
            name = str(model.get("name") or model.get("id") or "")
        else:
            name = str(model)
        if not name:
            continue
        mark = " selected" if name == selected else ""
        lines.append(f'<option value="{html.escape(name, quote=True)}"{mark}>'
                     f"{html.escape(name)}</option>")
    return "\n".join(lines)


_WIDGET_CSS = """
.atlas-chat { font-family: system-ui, sans-serif; max-width: 720px; margin: 1em auto; }
.atlas-chat .picker { display: flex; gap: .5em; align-items: center; margin-bottom: .5em; }
.atlas-chat .log { border: 1px solid #8884; border-radius: 8px; min-height: 240px;
  max-height: 420px; overflow-y: auto; padding: .75em; white-space: pre-wrap; }
.atlas-chat .msg { margin: .35em 0; }
.atlas-chat .msg.user { font-weight: 600; }
.atlas-chat .row { display: flex; gap: .5em; margin-top: .5em; }
.atlas-chat input[type=text] { flex: 1; padding: .5em; }
"""


def render_widget(config: AtlasChatConfig | None = None,
                  models=(), selected_model: str = "") -> str:
    """HTML fragment: model picker + streaming chat (JS uses textContent)."""
    cfg = config or AtlasChatConfig()
    selected = selected_model or cfg.default_model
    options = render_model_options(models, selected)
    if not options:
        fallback = html.escape(selected or "default", quote=True)
        options = f'<option value="{fallback}">{html.escape(selected or "default")}</option>'
    base_url_js = json.dumps(cfg.base_url)
    title = html.escape(cfg.title)
    placeholder = html.escape(cfg.placeholder, quote=True)
    return f"""<section class="atlas-chat" id="atlas-chat">
<style>{_WIDGET_CSS}</style>
<div class="picker">
  <strong>{title}</strong>
  <label>Model
    <select id="atlas-model">{options}</select>
  </label>
</div>
<div class="log" id="atlas-log" aria-live="polite"></div>
<form class="row" id="atlas-form">
  <input type="text" id="atlas-input" placeholder="{placeholder}" autocomplete="off">
  <button type="submit" id="atlas-send">Send</button>
</form>
<script>
(function () {{
  const BASE = {base_url_js};
  const modelSel = document.getElementById("atlas-model");
  const logEl = document.getElementById("atlas-log");
  const formEl = document.getElementById("atlas-form");
  const inputEl = document.getElementById("atlas-input");
  const history = [];

  function addMessage(kind, text) {{
    const div = document.createElement("div");
    div.className = "msg " + kind;
    div.textContent = (kind === "user" ? "You: " : "ATLAS: ") + text;
    logEl.appendChild(div);
    logEl.scrollTop = logEl.scrollHeight;
    return div;
  }}

  async function loadModels() {{
    try {{
      const resp = await fetch(BASE + "/api/models");
      if (!resp.ok) return;
      const data = await resp.json();
      const models = data.models || [];
      if (!models.length) return;
      const current = modelSel.value;
      modelSel.textContent = "";
      for (const m of models) {{
        const name = (m && (m.name || m.id)) || String(m);
        const opt = document.createElement("option");
        opt.value = name; opt.textContent = name;
        modelSel.appendChild(opt);
      }}
      if (current) modelSel.value = current;
    }} catch (e) {{ /* server-rendered options remain as fallback */ }}
  }}

  formEl.addEventListener("submit", async function (ev) {{
    ev.preventDefault();
    const prompt = inputEl.value.trim();
    if (!prompt) return;
    inputEl.value = "";
    addMessage("user", prompt);
    history.push({{role: "user", content: prompt}});
    const bubble = addMessage("assistant", "");
    let reply = "";
    try {{
      const resp = await fetch(BASE + "/v1/chat/completions", {{
        method: "POST",
        headers: {{"Content-Type": "application/json"}},
        body: JSON.stringify({{model: modelSel.value, messages: history, stream: true}}),
      }});
      if (!resp.ok || !resp.body) throw new Error("HTTP " + resp.status);
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {{
        const {{done, value}} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {{stream: true}});
        let nl;
        while ((nl = buffer.indexOf("\\n")) >= 0) {{
          let line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (!line) continue;
          if (line.startsWith("data:")) line = line.slice(5).trim();
          if (line === "[DONE]") break;
          try {{
            const payload = JSON.parse(line);
            const delta = payload.choices && payload.choices[0] &&
              payload.choices[0].delta && payload.choices[0].delta.content;
            if (delta) {{ reply += delta; bubble.textContent = "ATLAS: " + reply; }}
          }} catch (e) {{ /* skip malformed SSE lines */ }}
        }}
      }}
      history.push({{role: "assistant", content: reply}});
    }} catch (err) {{
      bubble.textContent = "ATLAS: [error: " + err.message + "]";
    }}
  }});

  loadModels();
}})();
</script>
</section>"""


def render_page(config: AtlasChatConfig | None = None, models=(),
                selected_model: str = "") -> str:
    """Full HTML document embedding the widget."""
    cfg = config or AtlasChatConfig()
    widget = render_widget(cfg, models, selected_model)
    title = html.escape(cfg.title)
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            "<meta charset=\"utf-8\">\n"
            f"<title>{title}</title>\n</head>\n<body>\n"
            f"<h1>{title}</h1>\n{widget}\n</body>\n</html>\n")


__all__ = [
    "AtlasChatError", "AtlasChatConfig", "parse_sse_stream", "stream_chat",
    "collect_chat", "render_model_options", "render_widget", "render_page",
]
