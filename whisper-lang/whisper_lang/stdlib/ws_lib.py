"""Whisper stdlib: RFC 6455 WebSocket frame codec, handshake helpers & local server (WHISP-298).

Everything is written from the RFC with zero external dependencies.  Pure helpers take and
return **Whisper runtime values** (``whisper_lang.vm.values``) and report failure as
``Result(False, Map{code, message, index})`` instead of raising; byte arrays are ``List`` of
``Int`` 0..255 (``Str`` is accepted as UTF-8 input, matching ``std.base64``).

Codec
    ``encode_frame(payload, opcode=TEXT, fin=True, mask=False, mask_key=None)`` builds one
    frame; clients must mask (random per-frame key unless supplied).  ``decode_frame(data,
    offset=0, expect_mask=None, max_length=...)`` validates one frame strictly -- RSV bits,
    known opcodes, control-frame rules (FIN + <=125 bytes), minimal length encoding, 64-bit
    length high bit, mask policy, close-code ranges -- and returns a ``Map`` with ``fin``,
    ``opcode``, ``masked``, ``length``, ``payload`` and ``next``.  ``decode_stream`` assembles
    fragmented messages and returns ``List`` of complete messages (text -> ``Str``, binary ->
    byte ``List``, control frames as-is); text frames must be valid UTF-8.

Handshake
    ``accept_key`` (RFC vector tested), ``handshake_request``, ``parse_handshake``,
    ``handshake_response`` and ``handshake_accept`` validate ``GET``, ``Upgrade``,
    ``Connection``, ``Sec-WebSocket-Version: 13`` and the 16-byte key.

Server / client
    ``Server`` is a threaded loopback server that performs the upgrade handshake, validates
    every client frame (unmasked frames are a protocol error), echoes messages by default and
    can ``broadcast`` to every connected socket.  ``Client`` connects, masks its own frames,
    answers pings, reassembles fragments and reports close codes.  Socket errors raise the
    usual ``OSError``/``socket.timeout`` for these resource objects; ``try_connect`` returns a
    ``Result`` error map instead.
"""
from __future__ import annotations

import base64
import hashlib
import os
import secrets
import socket
import struct
import threading
import time
from typing import Any, Callable, Optional

from whisper_lang.vm.values import Bool, Int, List, Map, Result, Str, wmap

__all__ = ["encode_frame", "decode_frame", "decode_stream", "accept_key", "handshake_request",
           "parse_handshake", "handshake_response", "handshake_accept", "Client", "Server",
           "connect", "try_connect", "ok", "err", "OPCODE_CONTINUATION", "OPCODE_TEXT",
           "OPCODE_BINARY", "OPCODE_CLOSE", "OPCODE_PING", "OPCODE_PONG", "GUID",
           "MAX_MESSAGE_BYTES"]

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OPCODE_CONTINUATION = 0x0
OPCODE_TEXT = 0x1
OPCODE_BINARY = 0x2
OPCODE_CLOSE = 0x8
OPCODE_PING = 0x9
OPCODE_PONG = 0xA
DATA_OPCODES = (OPCODE_TEXT, OPCODE_BINARY)
CONTROL_OPCODES = (OPCODE_CLOSE, OPCODE_PING, OPCODE_PONG)
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CLOSE_CODES = {1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014}


# ====================================================================== Result helpers
def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str, index: int = -1) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)),
                               (Str("index"), Int(index))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str, index: int = -1, close_code: int = 1002) -> None:
        super().__init__(message)
        self.code, self.message, self.index = code, message, index
        self.close_code = close_code

    def result(self) -> Result:
        return err(self.code, self.message, self.index)


def _to_bytes(data: Any) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, memoryview):
        return data.tobytes()
    if isinstance(data, Str):
        return data.text.encode("utf-8")
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, List):
        out = bytearray()
        for item in data.items:
            if not isinstance(item, Int) or not 0 <= item.n <= 255:
                raise _Fail("type", "byte arrays must contain Int values 0..255")
            out.append(item.n)
        return bytes(out)
    if isinstance(data, (list, tuple)):
        return bytes(data)
    raise _Fail("type", "expected Str, byte List or bytes, got %s" % type(data).__name__)


def _byte_list(raw: bytes) -> List:
    return List(tuple(Int(byte) for byte in raw))


def _map(pairs: list[tuple[str, Any]]) -> Map:
    return wmap([(Str(key), value) for key, value in pairs])


# ====================================================================== frame codec
def encode_frame(payload: Any = b"", opcode: int = OPCODE_TEXT, fin: bool = True,
                 mask: bool = False, mask_key: Any = None) -> Result:
    """Encode one RFC 6455 frame; returns a byte ``List``."""
    try:
        raw = _to_bytes(payload)
        return ok(_byte_list(_encode_frame(raw, opcode, fin, mask, mask_key)))
    except _Fail as failure:
        return failure.result()


def _encode_frame(raw: bytes, opcode: int, fin: bool, mask: bool,
                  mask_key: Any = None) -> bytes:
    if opcode not in (OPCODE_CONTINUATION, OPCODE_TEXT, OPCODE_BINARY) + CONTROL_OPCODES:
        raise _Fail("opcode", "invalid opcode 0x%x" % opcode)
    if opcode in CONTROL_OPCODES:
        if not fin:
            raise _Fail("control", "control frames must not be fragmented")
        if len(raw) > 125:
            raise _Fail("control", "control frame payload may not exceed 125 bytes")
    elif opcode == OPCODE_CONTINUATION and not raw:
        raise _Fail("frame", "continuation frame with an empty payload")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise _Fail("limit", "payload exceeds %d bytes" % MAX_MESSAGE_BYTES, close_code=1009)

    header = bytearray()
    header.append((0x80 if fin else 0x00) | opcode)
    length = len(raw)
    if length <= 125:
        header.append((0x80 if mask else 0) | length)
    elif length <= 0xFFFF:
        header.append((0x80 if mask else 0) | 126)
        header += struct.pack("!H", length)
    else:
        header.append((0x80 if mask else 0) | 127)
        header += struct.pack("!Q", length)

    body = raw
    if mask:
        if mask_key is None:
            key = secrets.token_bytes(4)
        else:
            key = _to_bytes(mask_key)
            if len(key) != 4:
                raise _Fail("mask", "mask key must be exactly 4 bytes")
        header += key
        body = bytes(byte ^ key[i % 4] for i, byte in enumerate(raw))
    return bytes(header) + body


def decode_frame(data: Any, offset: int = 0, expect_mask: Optional[bool] = None,
                 max_length: int = MAX_MESSAGE_BYTES) -> Result:
    """Decode exactly one frame starting at ``offset``; returns ``Map`` incl. ``next`` offset."""
    try:
        raw = _to_bytes(data)
        frame = _decode_frame(raw, offset, expect_mask, max_length)
        return ok(_map([
            ("fin", Bool(frame["fin"])),
            ("opcode", Int(frame["opcode"])),
            ("masked", Bool(frame["masked"])),
            ("length", Int(frame["length"])),
            ("payload", _byte_list(frame["payload"])),
            ("next", Int(frame["next"])),
        ]))
    except _Fail as failure:
        return failure.result()


def _decode_frame(raw: bytes, offset: int, expect_mask: Optional[bool],
                  max_length: int) -> dict:
    start = offset
    if offset < 0 or offset > len(raw):
        raise _Fail("frame", "offset outside buffer", offset)
    if len(raw) - offset < 2:
        raise _Fail("incomplete", "need at least 2 header bytes", start)
    first, second = raw[offset], raw[offset + 1]
    if first & 0x70:
        raise _Fail("rsv", "RSV bits must be zero (no extensions negotiated)", start)
    fin = bool(first & 0x80)
    opcode = first & 0x0F
    if opcode not in (OPCODE_CONTINUATION, OPCODE_TEXT, OPCODE_BINARY) + CONTROL_OPCODES:
        raise _Fail("opcode", "unknown opcode 0x%x" % opcode, start)
    masked = bool(second & 0x80)
    length = second & 0x7F
    index = offset + 2
    if length == 126:
        if len(raw) - index < 2:
            raise _Fail("incomplete", "truncated 16-bit length", index)
        length = struct.unpack("!H", raw[index:index + 2])[0]
        index += 2
        if length < 126:
            raise _Fail("length", "non-minimal 16-bit length encoding", index - 2)
    elif length == 127:
        if len(raw) - index < 8:
            raise _Fail("incomplete", "truncated 64-bit length", index)
        value = struct.unpack("!Q", raw[index:index + 8])[0]
        index += 8
        if value & (1 << 63):
            raise _Fail("length", "64-bit length high bit must be zero", index - 8)
        if value < 65536:
            raise _Fail("length", "non-minimal 64-bit length encoding", index - 8)
        length = value
    if opcode in CONTROL_OPCODES:
        if not fin:
            raise _Fail("control", "control frames must not be fragmented", start)
        if length > 125:
            raise _Fail("control", "control frame payload may not exceed 125 bytes", start)
    if length > max_length:
        raise _Fail("too_large", "frame length %d exceeds limit %d" % (length, max_length),
                    start, close_code=1009)
    if expect_mask is not None and masked != expect_mask:
        raise _Fail("mask", "expected %smasked frame" % ("" if expect_mask else "un"),
                    start)
    key = b""
    if masked:
        if len(raw) - index < 4:
            raise _Fail("incomplete", "truncated mask key", index)
        key = raw[index:index + 4]
        index += 4
    if len(raw) - index < length:
        raise _Fail("incomplete", "payload truncated (%d of %d bytes)" %
                    (len(raw) - index, length), index)
    payload = raw[index:index + length]
    if masked:
        payload = bytes(byte ^ key[i % 4] for i, byte in enumerate(payload))
    index += length
    if opcode == OPCODE_CLOSE and length:
        if length == 1:
            raise _Fail("close_code", "close payload of 1 byte is invalid", index - length)
        code = struct.unpack("!H", payload[:2])[0]
        if not _valid_close_code(code):
            raise _Fail("close_code", "invalid close code %d" % code, index - length)
        try:
            payload[2:].decode("utf-8")
        except UnicodeDecodeError:
            raise _Fail("utf8", "close reason is not valid UTF-8", index - length,
                        close_code=1007)
    return {"fin": fin, "opcode": opcode, "masked": masked, "length": length,
            "payload": payload, "next": index}


def _valid_close_code(code: int) -> bool:
    return code in CLOSE_CODES or 3000 <= code <= 4999


def decode_stream(data: Any, expect_mask: Optional[bool] = None,
                  max_length: int = MAX_MESSAGE_BYTES) -> Result:
    """Decode every complete message/frame in ``data``; trailing partial bytes are ignored."""
    try:
        raw = _to_bytes(data)
        return ok(List(tuple(_assemble(raw, 0, expect_mask, max_length)[0])))
    except _Fail as failure:
        return failure.result()


def _assemble(raw: bytes, offset: int, expect_mask: Optional[bool],
              max_length: int) -> tuple[list[Map], int]:
    frames = []
    frag_opcode: Optional[int] = None
    parts = bytearray()
    pos = offset
    while pos < len(raw):
        if len(raw) - pos < 2:
            break
        try:
            frame = _decode_frame(raw, pos, expect_mask, max_length)
        except _Fail as failure:
            if failure.code == "incomplete":
                break
            raise
        pos = frame["next"]
        opcode = frame["opcode"]
        if opcode in CONTROL_OPCODES:
            pairs = [("opcode", Int(opcode)), ("fin", Bool(True)),
                     ("payload", _byte_list(frame["payload"]))]
            if opcode == OPCODE_CLOSE:
                if frame["payload"]:
                    pairs.append(("code", Int(struct.unpack("!H", frame["payload"][:2])[0])))
                    pairs.append(("reason", Str(frame["payload"][2:].decode("utf-8", "replace"))))
                else:
                    pairs.append(("code", Int(1005)))
                    pairs.append(("reason", Str("")))
            frames.append(wmap([(Str(key), value) for key, value in pairs]))
            continue
        if opcode == OPCODE_CONTINUATION:
            if frag_opcode is None:
                raise _Fail("frame", "continuation frame without a message in progress", pos)
            parts += frame["payload"]
            if len(parts) > max_length:
                raise _Fail("too_large", "message exceeds limit %d" % max_length,
                            close_code=1009)
            if frame["fin"]:
                frames.append(_message(frag_opcode, bytes(parts)))
                frag_opcode, parts = None, bytearray()
        else:
            if frag_opcode is not None:
                raise _Fail("frame", "new data frame before fragmented message finished", pos)
            if frame["fin"]:
                frames.append(_message(opcode, frame["payload"]))
            else:
                frag_opcode, parts = opcode, bytearray(frame["payload"])
    if frag_opcode is not None:
        raise _Fail("incomplete", "fragmented message is unfinished", pos)
    return frames, pos


def _message(opcode: int, payload: bytes) -> Map:
    if opcode == OPCODE_TEXT:
        try:
            return _map([("opcode", Int(opcode)), ("text", Str(payload.decode("utf-8")))])
        except UnicodeDecodeError:
            raise _Fail("utf8", "text frame is not valid UTF-8", close_code=1007)
    return _map([("opcode", Int(opcode)), ("payload", _byte_list(payload))])


# ====================================================================== handshake
def accept_key(key: Any) -> Result:
    """Compute ``Sec-WebSocket-Accept`` for a client key (RFC 6455 section 4.2.2)."""
    try:
        raw = _to_bytes(key).strip()
        try:
            decoded = base64.b64decode(raw, validate=True)
        except Exception:
            raise _Fail("handshake", "Sec-WebSocket-Key is not valid base64")
        if len(decoded) != 16:
            raise _Fail("handshake", "Sec-WebSocket-Key must decode to 16 bytes")
        digest = hashlib.sha1(raw + GUID.encode("ascii")).digest()
        return ok(Str(base64.b64encode(digest).decode("ascii")))
    except _Fail as failure:
        return failure.result()


def handshake_request(host: Any, path: Any = "/", key: Any = None,
                      headers: Any = None) -> Result:
    """Build a client upgrade request; returns ``Map{request, key}``."""
    try:
        host_text = _to_bytes(host).decode("utf-8")
        path_text = _to_bytes(path).decode("utf-8") or "/"
        key_text = (_to_bytes(key).decode("ascii") if key is not None
                    else base64.b64encode(secrets.token_bytes(16)).decode("ascii"))
        lines = ["GET %s HTTP/1.1" % path_text, "Host: %s" % host_text,
                 "Upgrade: websocket", "Connection: Upgrade",
                 "Sec-WebSocket-Key: %s" % key_text, "Sec-WebSocket-Version: 13"]
        if headers:
            for name, value in dict(headers).items():
                lines.append("%s: %s" % (name, value))
        return ok(_map([("request", Str("\r\n".join(lines) + "\r\n\r\n")), ("key", Str(key_text))]))
    except _Fail as failure:
        return failure.result()


def parse_handshake(data: Any) -> Result:
    """Parse a client upgrade request into ``Map{method, path, version, headers, key}``."""
    try:
        text = _to_bytes(data).decode("utf-8", "replace")
        head = text.split("\r\n\r\n", 1)[0]
        lines = head.split("\r\n")
        if not lines or not lines[0]:
            raise _Fail("handshake", "empty request")
        parts = lines[0].split(" ")
        if len(parts) != 3 or not parts[2].startswith("HTTP/"):
            raise _Fail("handshake", "malformed request line %r" % lines[0])
        method, path, version = parts
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            if ":" not in line:
                raise _Fail("handshake", "malformed header line %r" % line)
            name, value = line.split(":", 1)
            name = name.strip().lower()
            value = value.strip()
            headers[name] = headers[name] + ", " + value if name in headers else value
        return ok(_map([
            ("method", Str(method)),
            ("path", Str(path)),
            ("version", Str(version)),
            ("headers", wmap([(Str(name), Str(value)) for name, value in sorted(headers.items())])),
            ("key", Str(headers.get("sec-websocket-key", ""))),
        ]))
    except _Fail as failure:
        return failure.result()


def handshake_response(key: Any, extra_headers: Any = None) -> Result:
    """Build the ``101 Switching Protocols`` response for ``key``."""
    accepted = accept_key(key)
    if not accepted.ok:
        return accepted
    lines = ["HTTP/1.1 101 Switching Protocols", "Upgrade: websocket",
             "Connection: Upgrade", "Sec-WebSocket-Accept: %s" % accepted.value.text]
    if extra_headers:
        try:
            for name, value in dict(extra_headers).items():
                lines.append("%s: %s" % (name, value))
        except (TypeError, ValueError):
            return err("handshake", "extra_headers must be a mapping")
    return ok(Str("\r\n".join(lines) + "\r\n\r\n"))


def handshake_accept(data: Any, extra_headers: Any = None) -> Result:
    """Validate a client upgrade request; returns ``Map{key, path, response}``."""
    parsed = parse_handshake(data)
    if not parsed.ok:
        return parsed
    fields = dict(parsed.value.items)
    get = lambda name: fields[Str(name)].text  # noqa: E731
    if get("method") != "GET":
        return err("handshake", "WebSocket upgrade must use GET")
    headers = dict(fields[Str("headers")].items)
    lowered = {key.text.lower(): value.text.lower() for key, value in headers.items()}
    if lowered.get("upgrade", "").lower() != "websocket":
        return err("handshake", "missing 'Upgrade: websocket'")
    if "upgrade" not in lowered.get("connection", ""):
        return err("handshake", "missing 'Connection: Upgrade'")
    if lowered.get("sec-websocket-version") != "13":
        return err("handshake", "Sec-WebSocket-Version must be 13")
    key = get("key")
    if not key:
        return err("handshake", "missing Sec-WebSocket-Key")
    response = handshake_response(key, extra_headers)
    if not response.ok:
        return response
    return ok(_map([("key", Str(key)), ("path", fields[Str("path")]),
                    ("response", response.value)]))


# ====================================================================== socket plumbing
class _FrameReader:
    """Reads and assembles messages from one socket (raises ``_Fail`` / ``OSError``)."""

    def __init__(self, sock: socket.socket, expect_mask: bool, max_message: int) -> None:
        self.sock = sock
        self.expect_mask = expect_mask
        self.max_message = max_message
        self.frag_opcode: Optional[int] = None
        self.parts = bytearray()

    def _read_exact(self, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            chunk = self.sock.recv(count - len(chunks))
            if not chunk:
                raise ConnectionError("peer closed the socket")
            chunks += chunk
        return bytes(chunks)

    def read_message(self) -> Map:
        while True:
            header = self._read_exact(2)
            first, second = header[0], header[1]
            length = second & 0x7F
            extra = b""
            if length == 126:
                extra = self._read_exact(2)
            elif length == 127:
                extra = self._read_exact(8)
            mask_key = self._read_exact(4) if second & 0x80 else b""
            if length == 126:
                length = struct.unpack("!H", extra)[0]
            elif length == 127:
                length = struct.unpack("!Q", extra)[0]
            if length > self.max_message:
                raise _Fail("too_large", "message exceeds limit %d" % self.max_message,
                            close_code=1009)
            body = self._read_exact(length) if length else b""
            frame = _decode_frame(header + extra + mask_key + body, 0, self.expect_mask,
                                  self.max_message)
            opcode = frame["opcode"]
            if opcode in CONTROL_OPCODES:
                return _frame_message(frame)
            if opcode == OPCODE_CONTINUATION:
                if self.frag_opcode is None:
                    raise _Fail("frame", "continuation frame without a message in progress")
                self.parts += frame["payload"]
                if len(self.parts) > self.max_message:
                    raise _Fail("too_large", "message exceeds limit %d" % self.max_message,
                                close_code=1009)
                if frame["fin"]:
                    message = _message(self.frag_opcode, bytes(self.parts))
                    self.frag_opcode, self.parts = None, bytearray()
                    return message
                continue
            if self.frag_opcode is not None:
                raise _Fail("frame", "new data frame before fragmented message finished")
            if frame["fin"]:
                return _message(opcode, frame["payload"])
            self.frag_opcode, self.parts = opcode, bytearray(frame["payload"])


def _frame_message(frame: dict) -> Map:
    payload = frame["payload"]
    if frame["opcode"] == OPCODE_TEXT:
        return _message(OPCODE_TEXT, payload)
    if frame["opcode"] == OPCODE_CLOSE:
        code = struct.unpack("!H", payload[:2])[0] if payload else 1005
        reason = payload[2:].decode("utf-8", "replace")
        return _map([("opcode", Int(OPCODE_CLOSE)), ("code", Int(code)),
                     ("reason", Str(reason)), ("payload", _byte_list(payload))])
    return _map([("opcode", Int(frame["opcode"])), ("payload", _byte_list(payload))])


class _Conn:
    def __init__(self, sock: socket.socket, address: tuple, server: "Server") -> None:
        self.sock = sock
        self.address = address
        self.server = server
        self.lock = threading.Lock()
        self.closed = False
        self.reader = _FrameReader(sock, expect_mask=True, max_message=server.max_message)

    def send_raw(self, frame: bytes) -> None:
        with self.lock:
            if not self.closed:
                self.sock.sendall(frame)

    def send(self, payload: Any, opcode: int = OPCODE_TEXT) -> None:
        if opcode in DATA_OPCODES:
            raw = _to_bytes(payload)
        else:
            raw = payload if isinstance(payload, bytes) else _to_bytes(payload)
        self.send_raw(_encode_frame(raw, opcode, True, False))

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed:
            return
        try:
            self.send_raw(_close_frame(code, reason))
        except OSError:
            pass
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        # Drain unread bytes so Windows closes with FIN, not RST, and the close frame arrives.
        try:
            self.sock.settimeout(0.2)
            while self.sock.recv(4096):
                pass
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def run(self) -> None:
        try:
            while not self.closed and not self.server.stopping:
                message = self.reader.read_message()
                opcode = dict(message.items)[Str("opcode")].n
                if opcode == OPCODE_CLOSE:
                    self.close(1000)
                    break
                if opcode == OPCODE_PING:
                    payload = bytes(item.n for item in dict(message.items)[Str("payload")].items)
                    self.send_raw(_encode_frame(payload, OPCODE_PONG, True, False))
                    if self.server.on_ping:
                        self.server.on_ping(self, message)
                    continue
                if opcode == OPCODE_PONG:
                    if self.server.on_pong:
                        self.server.on_pong(self, message)
                    continue
                reply = self.server.on_message(self, message) if self.server.on_message else None
                if reply is not None:
                    self.send(reply)
                elif self.server.echo:
                    self.send_raw(_encode_frame(_message_payload(message, opcode), opcode,
                                                True, False))
        except _Fail as failure:
            try:
                self.close(failure.close_code, failure.message[:120])
            except OSError:
                pass
        except (OSError, ConnectionError):
            pass
        finally:
            self.server._drop(self)


def _message_payload(message: Map, opcode: int) -> bytes:
    fields = dict(message.items)
    if Str("text") in fields:
        return _to_bytes(fields[Str("text")])
    if Str("payload") in fields:
        return bytes(item.n for item in fields[Str("payload")].items)
    raise _Fail("frame", "message for opcode %d has no payload" % opcode)


def _close_frame(code: int, reason: str = "") -> bytes:
    if code == 1005:
        payload = b""
    else:
        payload = struct.pack("!H", code) + reason.encode("utf-8")[:123]
    return _encode_frame(payload, OPCODE_CLOSE, True, False)


class Server:
    """Threaded WebSocket echo/broadcast server bound to localhost by default."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, path: str = "/",
                 echo: bool = True, max_message: int = MAX_MESSAGE_BYTES,
                 on_message: Optional[Callable] = None, on_connect: Optional[Callable] = None,
                 on_close: Optional[Callable] = None, on_ping: Optional[Callable] = None,
                 on_pong: Optional[Callable] = None) -> None:
        self.host, self.port, self.path = host, port, path
        self.echo, self.max_message = echo, max_message
        self.on_message, self.on_connect = on_message, on_connect
        self.on_close, self.on_ping, self.on_pong = on_close, on_ping, on_pong
        self._listener: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._conns: list[_Conn] = []
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self.stopping = False
        self.ready = threading.Event()

    def start(self) -> "Server":
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(16)
        listener.settimeout(0.2)
        self._listener = listener
        self.port = listener.getsockname()[1]
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        self.ready.set()
        return self

    def __enter__(self) -> "Server":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    @property
    def url(self) -> str:
        return "ws://%s:%d%s" % (self.host, self.port, self.path)

    @property
    def clients(self) -> int:
        with self._lock:
            return len(self._conns)

    @property
    def connections(self) -> list:
        with self._lock:
            return list(self._conns)

    def _accept_loop(self) -> None:
        while not self.stopping and self._listener is not None:
            try:
                sock, address = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            sock.settimeout(5.0)
            thread = threading.Thread(target=self._handshake, args=(sock, address), daemon=True)
            thread.start()

    def _handshake(self, sock: socket.socket, address: tuple) -> None:
        try:
            request = bytearray()
            while b"\r\n\r\n" not in request and len(request) < 8192:
                chunk = sock.recv(2048)
                if not chunk:
                    sock.close()
                    return
                request += chunk
            accepted = handshake_accept(bytes(request))
            if not accepted.ok:
                body = b"bad websocket handshake"
                sock.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n"
                             b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                sock.close()
                return
            path = dict(accepted.value.items)[Str("path")].text
            if self.path != "*" and path.split("?")[0] != self.path:
                body = b"unknown websocket path"
                sock.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
                sock.close()
                return
            sock.sendall(dict(accepted.value.items)[Str("response")].text.encode("utf-8"))
            sock.settimeout(None)
            conn = _Conn(sock, address, self)
            with self._lock:
                self._conns.append(conn)
            thread = threading.Thread(target=conn.run, daemon=True)
            self._threads.append(thread)
            thread.start()
            if self.on_connect:
                self.on_connect(conn)
        except (OSError, _Fail):
            try:
                sock.close()
            except OSError:
                pass

    def _drop(self, conn: _Conn) -> None:
        with self._lock:
            if conn in self._conns:
                self._conns.remove(conn)
        if self.on_close:
            try:
                self.on_close(conn)
            except Exception:
                pass

    def broadcast(self, payload: Any, opcode: int = OPCODE_TEXT) -> int:
        """Send ``payload`` to every connected client; returns the number reached."""
        sent = 0
        for conn in self.connections:
            try:
                conn.send(payload, opcode)
                sent += 1
            except OSError:
                continue
        return sent

    def stop(self) -> None:
        self.stopping = True
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        for conn in self.connections:
            conn.close(1001, "server shutdown")
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2)
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout=2)


class Client:
    """Blocking WebSocket client (masks outgoing frames, reassembles fragments)."""

    def __init__(self, sock: socket.socket, key: str = "",
                 max_message: int = MAX_MESSAGE_BYTES) -> None:
        self.sock = sock
        self.key = key
        self.max_message = max_message
        self.reader = _FrameReader(sock, expect_mask=False, max_message=max_message)
        self.closed = False

    @classmethod
    def connect(cls, host: str = "127.0.0.1", port: int = 8080, path: str = "/",
                timeout: float = 3.0, max_message: int = MAX_MESSAGE_BYTES) -> "Client":
        sock = socket.create_connection((host, port), timeout=timeout)
        try:
            sock.settimeout(timeout)
            request = handshake_request("%s:%d" % (host, port), path)
            if not request.ok:
                raise OSError("cannot build handshake")
            key = dict(request.value.items)[Str("key")].text
            sock.sendall(dict(request.value.items)[Str("request")].text.encode("utf-8"))
            response = bytearray()
            while b"\r\n\r\n" not in response and len(response) < 16384:
                chunk = sock.recv(2048)
                if not chunk:
                    raise OSError("server closed during handshake")
                response += chunk
            head = bytes(response).split(b"\r\n\r\n", 1)[0].decode("utf-8", "replace")
            lines = head.split("\r\n")
            if not lines or "101" not in lines[0].split(" ")[1:2]:
                raise OSError("server rejected upgrade: %s" % (lines[0] if lines else "?"))
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    name, value = line.split(":", 1)
                    headers[name.strip().lower()] = value.strip()
            expected = accept_key(key)
            if not expected.ok or headers.get("sec-websocket-accept") != expected.value.text:
                raise OSError("invalid Sec-WebSocket-Accept from server")
            sock.settimeout(None)
            return cls(sock, key, max_message)
        except BaseException:
            sock.close()
            raise

    def send_text(self, text: Any) -> Result:
        return self._send(text, OPCODE_TEXT)

    def send_binary(self, data: Any) -> Result:
        return self._send(data, OPCODE_BINARY)

    def _send(self, payload: Any, opcode: int) -> Result:
        if self.closed:
            return err("state", "client is closed")
        try:
            raw = _to_bytes(payload)
            frame = _encode_frame(raw, opcode, True, True)
            self.sock.sendall(frame)
            return ok(Int(len(raw)))
        except _Fail as failure:
            return failure.result()
        except OSError as exc:
            return err("network", str(exc))

    def ping(self, data: Any = b"") -> Result:
        return self._send_control(data, OPCODE_PING)

    def pong(self, data: Any = b"") -> Result:
        return self._send_control(data, OPCODE_PONG)

    def _send_control(self, data: Any, opcode: int) -> Result:
        if self.closed:
            return err("state", "client is closed")
        try:
            frame = _encode_frame(_to_bytes(data), opcode, True, True)
            self.sock.sendall(frame)
            return ok(Int(0))
        except _Fail as failure:
            return failure.result()
        except OSError as exc:
            return err("network", str(exc))

    def recv(self, timeout: Optional[float] = None) -> Result:
        """Receive one message; pings are answered automatically and still returned."""
        if self.closed:
            return err("state", "client is closed")
        self.sock.settimeout(timeout)
        try:
            message = self.reader.read_message()
        except socket.timeout:
            return err("timeout", "no message within %ss" % timeout)
        except _Fail as failure:
            return failure.result()
        except (OSError, ConnectionError) as exc:
            return err("network", str(exc))
        opcode = dict(message.items)[Str("opcode")].n
        if opcode == OPCODE_PING:
            payload = bytes(item.n for item in dict(message.items)[Str("payload")].items)
            try:
                self.sock.sendall(_encode_frame(payload, OPCODE_PONG, True, True))
            except OSError:
                pass
        if opcode == OPCODE_CLOSE:
            self.closed = True
        return ok(message)

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed:
            return
        try:
            self.sock.sendall(_encode_frame(struct.pack("!H", code) + reason.encode("utf-8")[:123],
                                            OPCODE_CLOSE, True, True))
        except OSError:
            pass
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def connect(host: str = "127.0.0.1", port: int = 8080, path: str = "/",
            timeout: float = 3.0) -> Client:
    """Connect and raise ``OSError`` on failure (see ``try_connect`` for a ``Result``)."""
    return Client.connect(host, port, path, timeout)


def try_connect(host: str = "127.0.0.1", port: int = 8080, path: str = "/",
                timeout: float = 3.0) -> Result:
    """Connect and return ``Result(True, <Client>)`` or an error ``Map``."""
    try:
        return ok(Client.connect(host, port, path, timeout))
    except OSError as exc:
        return err("network", str(exc))


# ====================================================================== self test
def main() -> None:
    server = Server()
    server.start()
    try:
        client = Client.connect("127.0.0.1", server.port)
        try:
            sent = client.send_text("hello from whisper std.ws")
            if not sent.ok:
                raise SystemExit("send failed: %s" % sent.value)
            received = client.recv(timeout=5)
            if not received.ok:
                raise SystemExit("recv failed: %s" % received.value)
            text = dict(received.value.items)[Str("text")].text
            if text != "hello from whisper std.ws":
                raise SystemExit("echo mismatch: %r" % text)
        finally:
            client.close()
    finally:
        server.stop()
    print("WHISP-298 WS OK: echo round trip over %s" % server.url)


if __name__ == "__main__":
    main()
