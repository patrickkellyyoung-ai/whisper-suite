"""Acceptance tests for WHISP-298: ``std.ws`` RFC 6455 codec and local echo/broadcast server.

Run with ``pytest tests/v02/test_whisp_298_ws.py``.  Traffic goes over real loopback sockets.
"""
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.ws_lib import (  # noqa: E402
    Client,
    Server,
    accept_key,
    decode_frame,
    decode_stream,
    encode_frame,
    handshake_accept,
    handshake_request,
    parse_handshake,
    try_connect,
)
from whisper_lang.vm.values import Int, List, Str  # noqa: E402

TEXT, BINARY, CLOSE, PING, PONG = 1, 2, 8, 9, 10


def _bytes(result):
    """Flatten a Result holding a byte List into Python bytes."""
    assert result.ok, result.value
    return bytes(item.n for item in result.value.items)


def _field(result, name):
    assert result.ok, result.value
    return dict(result.value.items)[Str(name)]


def _wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _raw_handshake(server, path="/"):
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=5)
    request = handshake_request("127.0.0.1:%d" % server.port, path)
    sock.sendall(dict(request.value.items)[Str("request")].text.encode("utf-8"))
    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.recv(2048)
        assert chunk, "server closed during handshake"
        response += chunk
    assert b"101 Switching Protocols" in response
    return sock


def _read_frame(sock):
    head = sock.recv(2)
    assert len(head) == 2, "socket closed while reading frame"
    length = head[1] & 0x7F
    extra = b""
    if length == 126:
        extra = sock.recv(2)
        length = struct.unpack("!H", extra)[0]
    elif length == 127:
        extra = sock.recv(8)
        length = struct.unpack("!Q", extra)[0]
    body = b""
    while len(body) < length:
        chunk = sock.recv(length - len(body))
        assert chunk
        body += chunk
    return decode_frame(head + extra + body).value


# ====================================================================== codec
def test_unmasked_text_frame_wire_format():
    frame = encode_frame(Str("Hello"))
    assert _bytes(frame) == b"\x81\x05Hello"
    decoded = decode_frame(frame.value)
    assert _field(decoded, "opcode").n == TEXT
    assert _field(decoded, "length").n == 5
    assert _field(decoded, "masked").n is False
    assert _field(decoded, "next").n == 7
    payload = _field(decoded, "payload")
    assert bytes(item.n for item in payload.items) == b"Hello"


def test_masked_frame_round_trip_with_fixed_key():
    encoded = encode_frame("masked payload", opcode=TEXT, mask=True,
                           mask_key=List((Int(1), Int(2), Int(3), Int(4))))
    raw = _bytes(encoded)
    assert raw[1] & 0x80
    decoded = decode_frame(raw, expect_mask=True)
    assert _field(decoded, "masked").n is True
    payload = _field(decoded, "payload")
    assert bytes(item.n for item in payload.items) == b"masked payload"
    # A masked frame is a protocol error when a server-style decoder forbids masking.
    rejected = decode_frame(raw, expect_mask=False)
    assert not rejected.ok
    assert dict(rejected.value.items)[Str("code")].text == "mask"


def test_extended_lengths_and_limits():
    medium = encode_frame("x" * 200, mask=False)
    decoded = decode_frame(medium.value)
    assert _field(decoded, "length").n == 200
    big = encode_frame("y" * 70000, mask=False)
    decoded_big = decode_frame(big.value)
    assert _field(decoded_big, "length").n == 70000
    bounded = decode_frame(big.value, max_length=1024)
    assert not bounded.ok
    assert dict(bounded.value.items)[Str("code")].text == "too_large"


def test_fragmented_message_assembly():
    first = _bytes(encode_frame("Hel", opcode=TEXT, fin=False))
    second = _bytes(encode_frame("lo, ", opcode=0, fin=False))
    third = _bytes(encode_frame("world", opcode=0, fin=True))
    messages = decode_stream(first + second + third)
    assert messages.ok
    assert len(messages.value.items) == 1
    assert dict(messages.value.items[0].items)[Str("text")].text == "Hello, world"
    orphan = decode_stream(_bytes(encode_frame("x", opcode=0, fin=True)))
    assert not orphan.ok and dict(orphan.value.items)[Str("code")].text == "frame"


def test_control_frames_and_close_codes():
    ping = decode_frame(encode_frame(b"p", opcode=PING, mask=False).value)
    assert _field(ping, "opcode").n == PING
    too_long = encode_frame(b"z" * 126, opcode=PING, mask=False)
    assert not too_long.ok and dict(too_long.value.items)[Str("code")].text == "control"
    fragmented = encode_frame(b"z", opcode=PING, fin=False, mask=False)
    assert not fragmented.ok

    close = decode_frame(encode_frame(struct.pack("!H", 1000) + b"bye", opcode=CLOSE,
                                      mask=False).value)
    assert _field(close, "opcode").n == CLOSE
    one_byte = decode_frame(b"\x88\x01\x03")
    assert not one_byte.ok and dict(one_byte.value.items)[Str("code")].text == "close_code"
    forbidden = decode_frame(encode_frame(struct.pack("!H", 1005), opcode=CLOSE,
                                          mask=False).value)
    assert not forbidden.ok and dict(forbidden.value.items)[Str("code")].text == "close_code"


def test_malformed_frames_are_rejected():
    rsv = decode_frame(b"\xC1\x00")
    assert not rsv.ok and dict(rsv.value.items)[Str("code")].text == "rsv"
    bad_opcode = decode_frame(b"\x83\x00")
    assert not bad_opcode.ok and dict(bad_opcode.value.items)[Str("code")].text == "opcode"
    truncated = decode_frame(b"\x81\x05Hel")
    assert not truncated.ok and dict(truncated.value.items)[Str("code")].text == "incomplete"
    non_minimal = decode_frame(b"\x81\x7E\x00\x05Hello")
    assert not non_minimal.ok and dict(non_minimal.value.items)[Str("code")].text == "length"


def test_text_frames_must_be_utf8():
    invalid = b"\x81\x02\xC3\x28"
    decoded = decode_stream(invalid)
    assert not decoded.ok
    assert dict(decoded.value.items)[Str("code")].text == "utf8"
    binary = decode_stream(b"\x82\x02\xC3\x28")
    assert binary.ok
    payload = dict(binary.value.items[0].items)[Str("payload")]
    assert bytes(item.n for item in payload.items) == b"\xc3\x28"


# ====================================================================== handshake
def test_accept_key_rfc6455_vector():
    result = accept_key(Str("dGhlIHNhbXBsZSBub25jZQ=="))
    assert result.ok
    assert result.value.text == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    assert not accept_key(Str("not base64!!")).ok
    assert not accept_key(Str("c2hvcnQ=")).ok


def test_handshake_request_parse_and_accept_round_trip():
    request = handshake_request("example.test:80", "/chat?room=1",
                                key="dGhlIHNhbXBsZSBub25jZQ==")
    assert request.ok
    text = dict(request.value.items)[Str("request")].text
    parsed = parse_handshake(text)
    assert parsed.ok
    assert dict(parsed.value.items)[Str("path")].text == "/chat?room=1"
    headers = dict(dict(parsed.value.items)[Str("headers")].items)
    assert headers[Str("upgrade")].text == "websocket"
    accepted = handshake_accept(text, {"Sec-WebSocket-Protocol": "chat"})
    assert accepted.ok, accepted.value
    response = dict(accepted.value.items)[Str("response")].text
    assert "101 Switching Protocols" in response
    assert "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in response
    assert "Sec-WebSocket-Protocol: chat" in response

    no_version = text.replace("Sec-WebSocket-Version: 13", "Sec-WebSocket-Version: 8")
    bad = handshake_accept(no_version)
    assert not bad.ok and dict(bad.value.items)[Str("code")].text == "handshake"


# ====================================================================== live server
def test_live_echo_text_and_binary():
    server = Server().start()
    try:
        with Client.connect("127.0.0.1", server.port) as client:
            assert client.send_text("hello ws").ok
            reply = client.recv(timeout=5)
            assert reply.ok, reply.value
            assert dict(reply.value.items)[Str("opcode")].n == TEXT
            assert dict(reply.value.items)[Str("text")].text == "hello ws"

            assert client.send_binary(List((Int(0), Int(1), Int(255)))).ok
            binary = client.recv(timeout=5)
            payload = dict(binary.value.items)[Str("payload")]
            assert bytes(item.n for item in payload.items) == b"\x00\x01\xff"
    finally:
        server.stop()


def test_live_ping_pong_and_close_handshake():
    server = Server().start()
    client = Client.connect("127.0.0.1", server.port)
    try:
        assert client.ping(b"beat").ok
        pong = client.recv(timeout=5)
        assert dict(pong.value.items)[Str("opcode")].n == PONG
        payload = dict(pong.value.items)[Str("payload")]
        assert bytes(item.n for item in payload.items) == b"beat"

        assert _wait_for(lambda: server.clients == 1)
        client.close(1000, "done")
        assert _wait_for(lambda: server.clients == 0), "server did not drop closed client"
    finally:
        server.stop()


def test_broadcast_reaches_every_client():
    server = Server().start()
    first = Client.connect("127.0.0.1", server.port)
    second = Client.connect("127.0.0.1", server.port)
    try:
        assert _wait_for(lambda: server.clients == 2)
        assert server.broadcast("all clients") == 2
        for client in (first, second):
            message = client.recv(timeout=5)
            assert dict(message.value.items)[Str("text")].text == "all clients"
    finally:
        first.close()
        second.close()
        server.stop()


def test_custom_handler_replaces_echo():
    seen = []
    server = Server(on_message=lambda conn, message: "ACK " + dict(message.items)[Str("text")].text)
    server.start()
    try:
        with Client.connect("127.0.0.1", server.port) as client:
            client.send_text("write")
            reply = client.recv(timeout=5)
            assert dict(reply.value.items)[Str("text")].text == "ACK write"
        assert _wait_for(lambda: server.clients == 0)
    finally:
        server.stop()


def test_server_requires_masked_client_frames():
    server = Server().start()
    try:
        sock = _raw_handshake(server)
        sock.sendall(_bytes(encode_frame("unmasked", mask=False)))
        frame = _read_frame(sock)
        assert dict(frame.items)[Str("opcode")].n == CLOSE
        payload = bytes(item.n for item in dict(frame.items)[Str("payload")].items)
        assert struct.unpack("!H", payload[:2])[0] == 1002
        sock.close()
        assert _wait_for(lambda: server.clients == 0)
    finally:
        server.stop()


def test_fragmented_client_message_is_echoed_whole():
    server = Server().start()
    try:
        sock = _raw_handshake(server)
        key = List((Int(7), Int(8), Int(9), Int(10)))
        sock.sendall(_bytes(encode_frame("Hello, ", opcode=TEXT, fin=False, mask=True,
                                         mask_key=key)))
        sock.sendall(_bytes(encode_frame("fragments", opcode=0, fin=True, mask=True,
                                         mask_key=key)))
        frame = _read_frame(sock)
        payload = bytes(item.n for item in dict(frame.items)[Str("payload")].items)
        assert dict(frame.items)[Str("opcode")].n == TEXT
        assert payload.decode("utf-8") == "Hello, fragments"
        sock.close()
    finally:
        server.stop()


def test_oversized_message_closes_with_1009():
    server = Server(max_message=32).start()
    try:
        with Client.connect("127.0.0.1", server.port) as client:
            client.send_text("z" * 100)
            closed = client.recv(timeout=5)
            assert dict(closed.value.items)[Str("opcode")].n == CLOSE
            assert dict(closed.value.items)[Str("code")].n == 1009
    finally:
        server.stop()


def test_wrong_path_is_rejected_and_try_connect_reports_errors():
    server = Server(path="/live").start()
    try:
        with pytest.raises(OSError):
            Client.connect("127.0.0.1", server.port, "/nope", timeout=3)
        with Client.connect("127.0.0.1", server.port, "/live") as client:
            assert client.send_text("ok").ok
        failure = try_connect("127.0.0.1", 1, timeout=0.5)
        assert not failure.ok and dict(failure.value.items)[Str("code")].text == "network"
    finally:
        server.stop()


def test_on_connect_and_on_close_callbacks():
    events = []
    server = Server(on_connect=lambda conn: events.append("connect"),
                    on_close=lambda conn: events.append("close")).start()
    try:
        client = Client.connect("127.0.0.1", server.port)
        assert _wait_for(lambda: events.count("connect") == 1)
        client.close()
        assert _wait_for(lambda: events.count("close") == 1)
    finally:
        server.stop()


def main() -> None:
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for check in checks:
        check()
    print("WHISP-298 WS TESTS PASSED (%d tests)" % len(checks))


if __name__ == "__main__":
    main()
