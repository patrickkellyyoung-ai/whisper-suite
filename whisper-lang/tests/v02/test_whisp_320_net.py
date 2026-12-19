"""WHISP-320 acceptance: localhost TCP echo exchange, UDP, scan, DNS."""
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.net_lib import (  # noqa: E402
    TcpListener, UdpSocket, free_port, is_port_free, resolve, scan_ports,
    tcp_connect,
)

HOST = "127.0.0.1"


def _echo_server(listener):
    conn = listener.accept(timeout=10)
    assert conn.is_ok(), conn.error
    with conn.unwrap() as c:
        line = c.recv_line(timeout=5)
        assert line.is_ok()
        assert c.send_line("echo:" + line.value.rstrip("\n")).is_ok()


def test_tcp_echo_exchange():
    listener = TcpListener.bind_free(HOST).unwrap()
    port = listener.address[1]
    thread = threading.Thread(target=_echo_server, args=(listener,), daemon=True)
    thread.start()
    client = tcp_connect(HOST, port, timeout=5).unwrap()
    with client:
        assert client.send_line("hello whisper").is_ok()
        got = client.recv_line(timeout=5)
        assert got.is_ok() and got.value.strip() == "echo:hello whisper"
    thread.join(timeout=10)
    assert not thread.is_alive()
    listener.close()


def test_free_port_and_is_port_free():
    port = free_port(HOST).unwrap()
    assert isinstance(port, int) and 0 < port < 65536
    assert is_port_free(HOST, port).unwrap() is True
    listener = TcpListener.bind(HOST, port).unwrap()
    assert is_port_free(HOST, port).unwrap() is False  # occupied now
    listener.close()
    assert is_port_free(HOST, 70000).is_err()
    assert TcpListener.bind(HOST, -1).is_err()


def test_connect_refused_is_result_not_exception():
    port = free_port(HOST).unwrap()
    result = tcp_connect(HOST, port, timeout=3)
    # Windows may surface a refused localhost connect as ETIMEOUT; either
    # way it must be an Err result, never an exception.
    assert result.is_err() and result.error.code in ("ECONNREFUSED", "ETIMEOUT")


def test_scan_ports_finds_open_and_closed():
    listener = TcpListener.bind_free(HOST).unwrap()
    open_port = listener.address[1]
    closed_port = free_port(HOST).unwrap()
    while closed_port == open_port:
        closed_port = free_port(HOST).unwrap()
    result = scan_ports(HOST, [open_port, closed_port], timeout=1.0)
    assert result.is_ok()
    assert result.value == {open_port: True, closed_port: False}
    assert scan_ports(HOST, [0]).is_err()
    listener.close()


def test_udp_round_trip():
    server = UdpSocket.ephemeral(HOST).unwrap()
    host, port = server.address
    errors = []

    def responder():
        got = server.recv_from(timeout=10)
        if got.is_ok():
            data, peer = got.value
            server.send_to(b"pong:" + data, peer[0], peer[1])
        else:
            errors.append(got.error)

    thread = threading.Thread(target=responder, daemon=True)
    thread.start()
    client = UdpSocket.ephemeral(HOST).unwrap()
    assert client.send_to(b"ping", host, port).unwrap() == 4
    got = client.recv_from(timeout=5)
    assert got.is_ok() and got.value[0] == b"pong:ping"
    thread.join(timeout=10)
    assert errors == []
    client.close()
    server.close()
    # Timeout on a silent socket reports ETIMEOUT instead of hanging.
    quiet = UdpSocket.ephemeral(HOST).unwrap()
    timed = quiet.recv_from(timeout=0.3)
    assert timed.is_err() and timed.error.code == "ETIMEOUT"
    quiet.close()


def test_dns_resolution():
    result = resolve("localhost")
    assert result.is_ok()
    assert any(ip.startswith("127.") or ip == "::1" for ip in result.value)
    assert resolve("no-such-host.invalid.example").is_err()
    assert resolve("").is_err()


def test_bytes_exchange_and_bad_send():
    listener = TcpListener.bind_free(HOST).unwrap()
    port = listener.address[1]

    def responder():
        with listener.accept(timeout=10).unwrap() as c:
            data = c.recv(4, timeout=5).unwrap()
            c.send(b"got:" + data)

    thread = threading.Thread(target=responder, daemon=True)
    thread.start()
    with tcp_connect(HOST, port).unwrap() as client:
        assert client.send("text-not-bytes").is_err()  # type: ignore[arg-type]
        assert client.send(b"data").unwrap() == 4
        assert client.recv(64, timeout=5).unwrap() == b"got:data"
    thread.join(timeout=10)
    listener.close()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: TCP echo, UDP round-trip, port scan/free-port, DNS — failures as Results")
        print("WHISP-320 PASS: std.net TCP/UDP sockets, port scanner & free-port helper")
    raise SystemExit(rc)
