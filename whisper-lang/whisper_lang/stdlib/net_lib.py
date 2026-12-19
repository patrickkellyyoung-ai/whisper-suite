"""WHISP-320: std.net — TCP/UDP sockets, port scanner & free-port helper.

Result-wrapped networking for Whisper programs: ``Ok``/``Err(NetError)``
instead of tracebacks for the everyday failure modes (connection
refused, timeouts, DNS failures, occupied ports). TCP listener and
client with line/bytes helpers, a UDP socket for datagram exchanges,
``free_port``/``is_port_free`` availability checks, concurrent
``scan_ports``, and hostname resolution.
"""
from __future__ import annotations

import concurrent.futures
import socket
from dataclasses import dataclass


@dataclass(frozen=True)
class NetError:
    code: str
    message: str


@dataclass(frozen=True)
class Result:
    ok: bool
    value: object = None
    error: NetError | None = None

    def unwrap(self):
        if not self.ok:
            raise RuntimeError(f"unwrap of Err({self.error.code}: {self.error.message})")
        return self.value

    def is_ok(self) -> bool:
        return self.ok

    def is_err(self) -> bool:
        return not self.ok


def Ok(value=None) -> Result:
    return Result(True, value, None)


def Err(code: str, message: str) -> Result:
    return Result(False, None, NetError(code, message))


def _check_port(port) -> Result[int]:
    if not isinstance(port, int) or isinstance(port, bool) or not (0 < port < 65536):
        return Err("EINVAL", f"port must be an int in 1..65535, got {port!r}")
    return Ok(port)


def free_port(host: str = "127.0.0.1") -> Result[int]:
    """Ask the OS for a currently-free TCP port on ``host``."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, 0))
            return Ok(s.getsockname()[1])
    except OSError as exc:
        return Err("EIO", f"cannot find a free port on {host}: {exc}")


def is_port_free(host: str, port: int) -> Result[bool]:
    checked = _check_port(port)
    if checked.is_err():
        return checked
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.bind((host, port))
            return Ok(True)
    except OSError:
        return Ok(False)


def resolve(hostname: str, port: int = 0) -> Result[list[str]]:
    """DNS lookup -> list of IP address strings (v4 and/or v6)."""
    if not isinstance(hostname, str) or not hostname:
        return Err("EINVAL", f"hostname must be a non-empty string, got {hostname!r}")
    try:
        infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as exc:
        return Err("EDNS", f"cannot resolve {hostname!r}: {exc}")
    except OSError as exc:
        return Err("EIO", f"resolution of {hostname!r} failed: {exc}")
    ips = []
    for info in infos:
        ip = info[4][0]
        if ip not in ips:
            ips.append(ip)
    return Ok(ips)


def _sock_err(exc: OSError) -> Result:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return Err("ETIMEOUT", str(exc) or "operation timed out")
    if isinstance(exc, ConnectionRefusedError):
        return Err("ECONNREFUSED", str(exc))
    return Err("EIO", str(exc))


class TcpConnection:
    def __init__(self, sock: socket.socket, peer: tuple | None = None):
        self._sock = sock
        self.peer = peer or sock.getpeername()

    def send(self, data: bytes) -> Result[int]:
        if not isinstance(data, (bytes, bytearray)):
            return Err("EINVAL", f"send expects bytes, got {type(data).__name__}")
        try:
            self._sock.sendall(bytes(data))
            return Ok(len(data))
        except OSError as exc:
            return _sock_err(exc)

    def send_line(self, text: str) -> Result[int]:
        return self.send((text + "\n").encode("utf-8"))

    def recv(self, n: int = 4096, timeout: float | None = None) -> Result[bytes]:
        try:
            self._sock.settimeout(timeout)
            data = self._sock.recv(max(1, int(n)))
            return Ok(data)
        except OSError as exc:
            return _sock_err(exc)

    def recv_line(self, timeout: float | None = None) -> Result[str]:
        try:
            self._sock.settimeout(timeout)
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = self._sock.recv(1)
                if not chunk:
                    break
                buf += chunk
            return Ok(buf.decode("utf-8"))
        except OSError as exc:
            return _sock_err(exc)
        except UnicodeDecodeError as exc:
            return Err("EINVAL", f"line is not valid UTF-8: {exc}")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TcpListener:
    def __init__(self, sock: socket.socket):
        self._sock = sock
        self.address = sock.getsockname()

    @classmethod
    def bind(cls, host: str, port: int, backlog: int = 16) -> Result["TcpListener"]:
        checked = _check_port(port)
        if checked.is_err():
            return checked
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(backlog)
            return Ok(cls(sock))
        except OSError as exc:
            return _sock_err(exc)

    @classmethod
    def bind_free(cls, host: str = "127.0.0.1") -> Result["TcpListener"]:
        free = free_port(host)
        if free.is_err():
            return free
        return cls.bind(host, free.value)

    def accept(self, timeout: float | None = None) -> Result[TcpConnection]:
        try:
            self._sock.settimeout(timeout)
            conn, peer = self._sock.accept()
            return Ok(TcpConnection(conn, peer))
        except OSError as exc:
            return _sock_err(exc)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def tcp_connect(host: str, port: int, timeout: float = 5.0) -> Result[TcpConnection]:
    checked = _check_port(port)
    if checked.is_err():
        return checked
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
        return Ok(TcpConnection(sock))
    except OSError as exc:
        return _sock_err(exc)


class UdpSocket:
    def __init__(self, sock: socket.socket):
        self._sock = sock
        self.address = sock.getsockname()

    @classmethod
    def bind(cls, host: str, port: int) -> Result["UdpSocket"]:
        checked = _check_port(port)
        if checked.is_err():
            return checked
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind((host, port))
            return Ok(cls(sock))
        except OSError as exc:
            return _sock_err(exc)

    @classmethod
    def ephemeral(cls, host: str = "127.0.0.1") -> Result["UdpSocket"]:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind((host, 0))
            return Ok(cls(sock))
        except OSError as exc:
            return _sock_err(exc)

    def send_to(self, data: bytes, host: str, port: int) -> Result[int]:
        checked = _check_port(port)
        if checked.is_err():
            return checked
        try:
            sent = self._sock.sendto(bytes(data), (host, port))
            return Ok(sent)
        except OSError as exc:
            return _sock_err(exc)

    def recv_from(self, n: int = 4096, timeout: float | None = None) -> Result[tuple]:
        try:
            self._sock.settimeout(timeout)
            data, peer = self._sock.recvfrom(max(1, int(n)))
            return Ok((data, peer))
        except OSError as exc:
            return _sock_err(exc)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _probe(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def scan_ports(host: str, ports, timeout: float = 0.5,
               workers: int = 32) -> Result[dict]:
    """Probe ports concurrently -> {port: open_bool}."""
    ports = list(ports)
    for p in ports:
        checked = _check_port(p)
        if checked.is_err():
            return checked
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = pool.map(lambda p: (p, _probe(host, p, timeout)), ports)
    return Ok(dict(results))
