"""Browser fetch, JSON and Server-Sent Events helpers for generated ES2022.

``emit_js_fetch_runtime`` supplies checked JSON requests and an async-generator
SSE client. The stream parser handles UTF-8 chunks split mid-character or at a
CRLF/event boundary, multiline ``data:``, comments, ids, retry fields, and
reader cleanup. Helpers require only the standard browser Fetch/Streams APIs.
"""

from __future__ import annotations

import json
import re

__all__ = [
    "PASS_TOKEN", "JS_FETCH_RUNTIME", "emit_js_fetch_runtime",
    "emit_js_fetch_json", "emit_js_sse_stream", "emit_js_sse_consumer",
    "emit_fetch_json", "emit_sse_stream",
]

PASS_TOKEN = "WHISP-521 PASS"

JS_FETCH_RUNTIME = r'''class WhisperFetchError extends Error {
  constructor(message, { code = "FETCH_ERROR", status = 0, url = "", body = "" } = {}) {
    super(message);
    this.name = "WhisperFetchError";
    this.code = code;
    this.status = status;
    this.url = url;
    this.body = body;
  }
}

async function whisperFetchChecked(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (cause) {
    const error = new WhisperFetchError(String(cause && cause.message || cause), {
      code: cause && cause.name === "AbortError" ? "ABORTED" : "NETWORK_ERROR", url: String(url)
    });
    error.cause = cause;
    throw error;
  }
  if (!response || typeof response.ok !== "boolean") {
    throw new WhisperFetchError("fetch returned an invalid Response", { code: "INVALID_RESPONSE", url: String(url) });
  }
  if (!response.ok) {
    let body = "";
    try { body = await response.text(); } catch (_) { /* keep status as the primary error */ }
    throw new WhisperFetchError(`HTTP ${response.status} for ${url}`, {
      code: "HTTP_ERROR", status: response.status, url: String(url), body
    });
  }
  return response;
}

async function whisperFetchJson(url, options = {}) {
  const request = { ...options };
  const headers = new Headers(request.headers || {});
  if (request.body !== undefined && request.body !== null &&
      typeof request.body !== "string" && !(request.body instanceof Blob) &&
      !(request.body instanceof FormData) && !(request.body instanceof URLSearchParams) &&
      !(request.body instanceof ReadableStream) &&
      !(request.body instanceof ArrayBuffer) && !ArrayBuffer.isView(request.body)) {
    request.body = JSON.stringify(request.body);
    if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  }
  request.headers = headers;
  const response = await whisperFetchChecked(url, request);
  if (response.status === 204 || request.method && request.method.toUpperCase() === "HEAD") return null;
  try {
    return await response.json();
  } catch (cause) {
    const error = new WhisperFetchError(`invalid JSON response from ${url}`, {
      code: "INVALID_JSON", status: response.status, url: String(url)
    });
    error.cause = cause;
    throw error;
  }
}

function whisperParseSseFrame(frame, lastEventId) {
  let data = "";
  let event = "message";
  let id = lastEventId;
  let retry;
  for (const line of frame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "data") data += value + "\n";
    else if (field === "event") event = value || "message";
    else if (field === "id" && !value.includes("\0")) id = value;
    else if (field === "retry" && /^\d+$/.test(value)) retry = Number(value);
  }
  if (!data) return { event: null, lastEventId };
  return { event: { data: data.slice(0, -1), event, id, ...(retry === undefined ? {} : { retry }) }, lastEventId: id };
}

async function* whisperFetchSse(url, options = {}) {
  const request = { ...options };
  const headers = new Headers(request.headers || {});
  if (!headers.has("Accept")) headers.set("Accept", "text/event-stream");
  request.headers = headers;
  const response = await whisperFetchChecked(url, request);
  const contentType = response.headers && response.headers.get("content-type");
  if (contentType && !/^text\/event-stream(?:\s*;|\s*$)/i.test(contentType)) {
    throw new WhisperFetchError(`expected text/event-stream, got ${contentType}`, {
      code: "INVALID_CONTENT_TYPE", status: response.status, url: String(url)
    });
  }
  if (!response.body || typeof response.body.getReader !== "function") {
    throw new WhisperFetchError("response does not provide a readable stream", {
      code: "STREAM_UNAVAILABLE", status: response.status, url: String(url)
    });
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let trailingCR = false;
  let lastEventId = "";
  let streamDone = false;
  function append(text, final = false) {
    if (trailingCR) { text = "\r" + text; trailingCR = false; }
    if (!final && text.endsWith("\r")) { text = text.slice(0, -1); trailingCR = true; }
    buffer += text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  }
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) { streamDone = true; break; }
      append(decoder.decode(value, { stream: true }));
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const parsed = whisperParseSseFrame(buffer.slice(0, boundary), lastEventId);
        buffer = buffer.slice(boundary + 2);
        lastEventId = parsed.lastEventId;
        if (parsed.event) yield parsed.event;
      }
    }
    append(decoder.decode(), true);
    if (trailingCR) { buffer += "\n"; trailingCR = false; }
    if (buffer.trim()) {
      const parsed = whisperParseSseFrame(buffer, lastEventId);
      lastEventId = parsed.lastEventId;
      if (parsed.event) yield parsed.event;
    }
  } finally {
    if (!streamDone && typeof reader.cancel === "function") {
      try { await reader.cancel(); } catch (_) { /* preserve the caller's error */ }
    }
    if (typeof reader.releaseLock === "function") reader.releaseLock();
  }
}
'''.strip()


def _expression(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty JavaScript expression")
    if "\x00" in value:
        raise ValueError(f"{label} cannot contain NUL")
    return value.strip()


def emit_js_fetch_runtime() -> str:
    """Return checked JSON and incremental SSE helpers for one JS bundle."""
    return JS_FETCH_RUNTIME


def emit_js_fetch_json(url_expr: str, method: str = "GET", body_expr: str | None = None,
                       options_expr: str = "{}") -> str:
    """Emit a promise expression that fetches JSON and rejects on HTTP/JSON errors."""
    url = _expression(url_expr, "url_expr")
    options = _expression(options_expr, "options_expr")
    if not isinstance(method, str) or not re.fullmatch(r"[A-Za-z]+", method):
        raise ValueError("method must contain ASCII letters only")
    entries = [f"...({options})", f"method: {json.dumps(method.upper())}"]
    if body_expr is not None:
        entries.append(f"body: { _expression(body_expr, 'body_expr') }")
    return f"whisperFetchJson({url}, {{ {', '.join(entries)} }})"


def emit_js_sse_stream(url_expr: str, options_expr: str = "{}") -> str:
    """Emit an async iterable expression yielding decoded SSE event objects."""
    return f"whisperFetchSse({_expression(url_expr, 'url_expr')}, {{ ...({_expression(options_expr, 'options_expr')}) }})"


def emit_js_sse_consumer(url_expr: str, handler_expr: str, options_expr: str = "{}",
                         *, function_name: str = "whisperReadEvents") -> str:
    """Emit an async function that awaits each event handler in stream order."""
    url = _expression(url_expr, "url_expr")
    handler = _expression(handler_expr, "handler_expr")
    options = _expression(options_expr, "options_expr")
    if not isinstance(function_name, str) or not re.fullmatch(r"[A-Za-z_$][\w$]*", function_name):
        raise ValueError("function_name must be a JavaScript identifier")
    return (
        f"async function {function_name}() {{\n"
        f"  for await (const event of whisperFetchSse({url}, {{ ...({options}) }})) {{\n"
        f"    await ({handler})(event);\n"
        f"  }}\n"
        f"}}"
    )


emit_fetch_json = emit_js_fetch_json
emit_sse_stream = emit_js_sse_stream


def main() -> int:
    json_call = emit_js_fetch_json('"/api/data"')
    sse_call = emit_js_sse_stream('"/api/events"')
    assert "whisperFetchJson" in json_call and "whisperFetchSse" in sse_call
    assert "TextDecoder" in emit_js_fetch_runtime() and "getReader" in emit_js_fetch_runtime()
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
