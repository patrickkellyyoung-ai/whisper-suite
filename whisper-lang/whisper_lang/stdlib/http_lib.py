"""Result-returning HTTP client & TCP socket lifecycle for Whisper stdlib."""

from __future__ import annotations

import socket
import urllib.request
import urllib.error
import urllib.parse
from dataclasses import dataclass
from typing import Generic, TypeVar, Union, Optional

T = TypeVar("T")
E = TypeVar("E")


@dataclass(frozen=True)
class HttpError:
    code: str
    message: str


@dataclass(frozen=True)
class Ok(Generic[T]):
    value: T

    def is_ok(self) -> bool:
        return True

    def is_err(self) -> bool:
        return False

    def unwrap(self) -> T:
        return self.value


@dataclass(frozen=True)
class Err(Generic[E]):
    error: E

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True

    def unwrap(self) -> None:
        raise RuntimeError(f"Called unwrap() on Err: {self.error}")


Result = Union[Ok[T], Err[HttpError]]


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    headers: dict[str, str]
    body: str


def get(url: str, timeout: float = 10.0) -> Result[HttpResponse]:
    """HTTP GET request returning Result[HttpResponse, HttpError]."""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            headers = {k: v for k, v in resp.getheaders()}
            return Ok(HttpResponse(status_code=resp.status, headers=headers, body=body))
    except urllib.error.HTTPError as exc:
        return Err(HttpError(str(exc.code), exc.reason))
    except urllib.error.URLError as exc:
        return Err(HttpError("CONNECTION_ERROR", str(exc.reason)))
    except socket.timeout:
        return Err(HttpError("TIMEOUT", "Request timed out"))
    except Exception as exc:
        return Err(HttpError("UNKNOWN", str(exc)))


def post(url: str, data: Optional[str] = None, timeout: float = 10.0) -> Result[HttpResponse]:
    """HTTP POST request returning Result[HttpResponse, HttpError]."""
    try:
        body = data.encode("utf-8") if data else None
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            headers = {k: v for k, v in resp.getheaders()}
            return Ok(HttpResponse(status_code=resp.status, headers=headers, body=body))
    except urllib.error.HTTPError as exc:
        return Err(HttpError(str(exc.code), exc.reason))
    except urllib.error.URLError as exc:
        return Err(HttpError("CONNECTION_ERROR", str(exc.reason)))
    except socket.timeout:
        return Err(HttpError("TIMEOUT", "Request timed out"))
    except Exception as exc:
        return Err(HttpError("UNKNOWN", str(exc)))


class TcpSocket:
    """TCP socket wrapper with clean close lifecycle."""

    def __init__(self, host: str, port: int, timeout: float = 10.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._closed = False

    def send(self, data: bytes) -> Result[int]:
        if self._closed:
            return Err(HttpError("CLOSED", "Socket is closed"))
        try:
            return Ok(self._sock.send(data))
        except Exception as exc:
            return Err(HttpError("SEND_ERROR", str(exc)))

    def recv(self, bufsize: int = 4096) -> Result[bytes]:
        if self._closed:
            return Err(HttpError("CLOSED", "Socket is closed"))
        try:
            return Ok(self._sock.recv(bufsize))
        except Exception as exc:
            return Err(HttpError("RECV_ERROR", str(exc)))

    def close(self) -> Result[None]:
        if self._closed:
            return Err(HttpError("CLOSED", "Socket already closed"))
        try:
            self._sock.close()
            self._closed = True
            return Ok(None)
        except Exception as exc:
            return Err(HttpError("CLOSE_ERROR", str(exc)))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


__all__ = ["HttpError", "HttpResponse", "Result", "get", "post", "TcpSocket"]
