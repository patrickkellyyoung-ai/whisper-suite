"""HTTP + SSE / Streamable-HTTP MCP client transport for Whisper APEX v2.0."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterator, Optional


class McpTransportError(RuntimeError):
    """Raised when an HTTP/SSE MCP transport operation fails."""


def parse_sse_lines(lines: Iterator[bytes | str]) -> Iterator[Dict[str, str]]:
    """Parse Server-Sent Events (SSE) lines into {event, data, id} dicts."""
    event_name = "message"
    data_parts: list[str] = []
    event_id: Optional[str] = None

    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        line = line.rstrip("\r\n")

        if line == "":
            if data_parts:
                evt: Dict[str, str] = {
                    "event": event_name,
                    "data": "\n".join(data_parts),
                }
                if event_id is not None:
                    evt["id"] = event_id
                yield evt
            event_name = "message"
            data_parts = []
            event_id = None
            continue

        if line.startswith(":"):
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            value = value.lstrip(" ")
        else:
            field, value = line, ""

        if field == "event":
            event_name = value
        elif field == "data":
            data_parts.append(value)
        elif field == "id":
            event_id = value

    if data_parts:
        evt = {"event": event_name, "data": "\n".join(data_parts)}
        if event_id is not None:
            evt["id"] = event_id
        yield evt


class HttpMcpTransport:
    """Streamable-HTTP + SSE MCP client transport."""

    def __init__(
        self,
        endpoint_url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        if not endpoint_url or not endpoint_url.startswith(("http://", "https://")):
            raise ValueError(f"Invalid MCP endpoint URL: {endpoint_url!r}")
        self.endpoint_url = endpoint_url.rstrip("/")
        self.base_headers = dict(headers or {})
        self.timeout = float(timeout)
        self.session_id: Optional[str] = None
        self._closed = False

    def _build_headers(self, accept: str = "application/json, text/event-stream") -> Dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": accept,
            **self.base_headers,
        }
        if self.session_id:
            hdrs["Mcp-Session-Id"] = self.session_id
        return hdrs

    def send_request(
        self,
        payload: Dict[str, Any],
        on_sse_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Send a JSON-RPC request over Streamable-HTTP (handles JSON or SSE response)."""
        if self._closed:
            raise McpTransportError("Transport is closed")

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=body,
            headers=self._build_headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                ctype = (resp.headers.get("Content-Type") or "").lower()

                if "text/event-stream" in ctype:
                    last_json: Optional[Dict[str, Any]] = None
                    for evt in parse_sse_lines(resp):
                        try:
                            parsed = json.loads(evt["data"])
                        except json.JSONDecodeError:
                            continue
                        last_json = parsed
                        if on_sse_event is not None:
                            on_sse_event(parsed)
                    if last_json is None:
                        raise McpTransportError("SSE stream ended without JSON-RPC payload")
                    return last_json

                raw = resp.read().decode("utf-8")
                if not raw.strip():
                    return {}
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise McpTransportError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise McpTransportError(f"Connection error: {exc.reason}") from exc

    def close(self) -> None:
        self._closed = True
