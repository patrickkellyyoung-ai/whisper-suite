"""MCP initialize handshake and capability negotiator for Whisper APEX v2.0.

Pure protocol logic: builds the JSON-RPC ``initialize`` request, validates the
server's response, negotiates the protocol revision and the capability set,
and emits the ``notifications/initialized`` message that completes the
handshake. No sockets or subprocesses are opened here; transports call these
functions and own the I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# Newest first. The client offers the newest revision it knows and accepts the
# server's answer only if it is one of these.
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

CLIENT_INFO: dict[str, str] = {"name": "whisper-apex", "version": "2.0.0"}

# Server-side capability groups the client understands. Anything else a server
# advertises is ignored rather than trusted.
SERVER_FEATURES: tuple[str, ...] = ("tools", "resources", "prompts", "logging", "completions")

# Client-side capability groups the client may offer to the server.
CLIENT_FEATURES: tuple[str, ...] = ("roots", "sampling", "elicitation")


class HandshakeError(Exception):
    """Raised when the initialize exchange cannot produce a usable session."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class HandshakeResult:
    protocol_version: str
    server_name: str
    server_version: str
    capabilities: dict[str, dict[str, bool]] = field(default_factory=dict)
    instructions: str | None = None

    def supports(self, feature: str) -> bool:
        return feature in self.capabilities


def build_initialize_request(
    request_id: int | str,
    client_capabilities: Mapping[str, Any] | None = None,
    protocol_version: str = LATEST_PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Return the JSON-RPC ``initialize`` request the client must send first."""
    if protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
        raise HandshakeError(f"unsupported protocol version offered: {protocol_version!r}")
    caps = _client_caps(client_capabilities or {})
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "initialize",
        "params": {
            "protocolVersion": protocol_version,
            "capabilities": caps,
            "clientInfo": dict(CLIENT_INFO),
        },
    }


def build_initialized_notification() -> dict[str, Any]:
    """Return the ``notifications/initialized`` message sent after a good result."""
    return {"jsonrpc": "2.0", "method": "notifications/initialized"}


def negotiate_protocol(server_version: str) -> str:
    """Accept the server's chosen revision only if this client supports it."""
    if not isinstance(server_version, str) or server_version not in SUPPORTED_PROTOCOL_VERSIONS:
        raise HandshakeError(f"server selected unsupported protocol version: {server_version!r}")
    return server_version


def negotiate_capabilities(
    client_capabilities: Mapping[str, Any] | None,
    server_capabilities: Mapping[str, Any] | None,
) -> dict[str, dict[str, bool]]:
    """Intersect what the server advertises with what this client understands.

    A feature survives only if the server lists it. Its sub-flags (for example
    ``listChanged`` or ``subscribe``) survive only when they are boolean true on
    the server. Unknown server features are dropped. Client-side features are
    returned under the same key so the caller can see what was agreed.
    """
    server = server_capabilities or {}
    client = client_capabilities or {}
    agreed: dict[str, dict[str, bool]] = {}
    for feature in SERVER_FEATURES:
        if feature not in server:
            continue
        raw = server[feature]
        flags: dict[str, bool] = {}
        if isinstance(raw, Mapping):
            for flag, value in raw.items():
                if isinstance(value, bool) and value:
                    flags[str(flag)] = True
        agreed[feature] = flags
    # Client features the server knows how to use are only echoed when declared.
    for feature in CLIENT_FEATURES:
        if feature in client and client[feature] is not None:
            agreed.setdefault("client:" + feature, {})
    return agreed


def parse_initialize_result(
    response: Mapping[str, Any],
    request_id: int | str,
    client_capabilities: Mapping[str, Any] | None = None,
) -> HandshakeResult:
    """Validate the server's reply to ``initialize`` and build a session record."""
    if not isinstance(response, Mapping):
        raise HandshakeError("initialize response is not a JSON object")
    if response.get("jsonrpc") != "2.0":
        raise HandshakeError("initialize response is not JSON-RPC 2.0")
    if response.get("id") != request_id:
        raise HandshakeError(
            f"initialize response id {response.get('id')!r} does not match request {request_id!r}"
        )
    if "error" in response:
        err = response["error"] or {}
        code = err.get("code") if isinstance(err, Mapping) else None
        message = err.get("message", "unknown error") if isinstance(err, Mapping) else str(err)
        raise HandshakeError(f"server rejected initialize: {message}", code=code)

    result = response.get("result")
    if not isinstance(result, Mapping):
        raise HandshakeError("initialize result is missing or not an object")

    protocol = negotiate_protocol(result.get("protocolVersion"))
    info = result.get("serverInfo")
    if not isinstance(info, Mapping) or not isinstance(info.get("name"), str) or not info["name"]:
        raise HandshakeError("initialize result has no serverInfo.name")
    version = info.get("version", "")
    if not isinstance(version, str):
        raise HandshakeError("serverInfo.version must be a string")

    server_caps = result.get("capabilities")
    if server_caps is not None and not isinstance(server_caps, Mapping):
        raise HandshakeError("initialize result capabilities must be an object")

    instructions = result.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise HandshakeError("instructions must be a string when present")

    return HandshakeResult(
        protocol_version=protocol,
        server_name=info["name"],
        server_version=version,
        capabilities=negotiate_capabilities(_client_caps(client_capabilities or {}), server_caps),
        instructions=instructions,
    )


def _client_caps(caps: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the client features this client understands, as plain dicts."""
    out: dict[str, Any] = {}
    for feature in CLIENT_FEATURES:
        if feature in caps and caps[feature] is not None:
            value = caps[feature]
            out[feature] = dict(value) if isinstance(value, Mapping) else {}
    return out
