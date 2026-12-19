"""Typed, fail-closed bridge from Whisper programs to the APEX agent studio.

The bridge uses the small HTTP surface exposed by an APEX-compatible studio:
``GET /api/apex/status``, ``GET /api/apex/personas``, and
``POST /api/apex/tasks/run``.  Reads are safe to call at startup and return
``Result`` values when the studio is offline. Task execution additionally
requires an explicit ``approved=True`` from the caller and an approval token;
the bridge never turns a model suggestion into an authorized action itself.
"""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T = TypeVar("T")

__all__ = [
    "PASS_TOKEN", "ApexError", "Ok", "Err", "Result", "ApexBridge",
    "connect", "status", "personas", "run_task",
]

PASS_TOKEN = "WHISP-359 PASS"
DEFAULT_BASE_URL = "http://127.0.0.1:8787"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class ApexError:
    """A stable, serializable error returned by APEX operations."""

    code: str
    message: str
    status_code: int | None = None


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
class Err:
    error: ApexError

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True

    def unwrap(self) -> Any:
        raise RuntimeError(f"APEX {self.error.code}: {self.error.message}")


Result = Ok[T] | Err


class ApexBridge:
    """Small synchronous client for APEX status, persona and task APIs."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 3.0,
        token: str | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        base = (base_url or os.environ.get("WHISPER_APEX_URL") or DEFAULT_BASE_URL).strip()
        if not base.startswith(("http://", "https://")):
            raise ValueError("APEX base_url must use http:// or https://")
        self.base_url = base.rstrip("/")
        self.timeout = float(timeout)
        self.token = token

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Result[Any]:
        body = None if payload is None else json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base_url + path, data=body,
                                         headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    return Err(ApexError("RESPONSE_TOO_LARGE", "APEX response exceeded 2 MiB"))
                try:
                    decoded = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    return Err(ApexError("INVALID_RESPONSE", f"APEX returned invalid JSON: {exc}"))
                return Ok(decoded)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(MAX_RESPONSE_BYTES).decode("utf-8", errors="replace")
            except OSError:
                detail = str(exc.reason)
            return Err(ApexError("HTTP_ERROR", detail or str(exc.reason), exc.code))
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            code = "TIMEOUT" if isinstance(exc, (socket.timeout, TimeoutError)) else "OFFLINE"
            return Err(ApexError(code, str(reason)))

    def status(self) -> Result[dict[str, Any]]:
        """Return studio health metadata, or an explicit offline error."""
        return self._request("GET", "/api/apex/status")

    def personas(self) -> Result[list[dict[str, Any]]]:
        """Return configured personas without inventing defaults when offline."""
        result = self._request("GET", "/api/apex/personas")
        if isinstance(result, Err):
            return result
        value = result.value
        if isinstance(value, dict):
            value = value.get("personas")
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            return Err(ApexError("INVALID_RESPONSE", "personas response must contain a list of objects"))
        return Ok(value)

    def run_task(
        self,
        task: str,
        *,
        approved: bool = False,
        approval_token: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Result[dict[str, Any]]:
        """Run one explicitly approved studio task; unapproved calls make no request."""
        if not isinstance(task, str) or not task.strip():
            return Err(ApexError("INVALID_TASK", "task must be a non-empty string"))
        if not approved:
            return Err(ApexError("APPROVAL_REQUIRED", "set approved=True after human authorization"))
        credential = approval_token or self.token
        if not credential or not credential.strip():
            return Err(ApexError("APPROVAL_TOKEN_REQUIRED", "an approval token is required to run tasks"))
        if parameters is not None and not isinstance(parameters, dict):
            return Err(ApexError("INVALID_PARAMETERS", "parameters must be a JSON object"))
        result = self._request("POST", "/api/apex/tasks/run", {
            "task": task.strip(),
            "parameters": parameters or {},
            "approval_token": credential,
        })
        if isinstance(result, Err):
            return result
        if not isinstance(result.value, dict):
            return Err(ApexError("INVALID_RESPONSE", "task response must be a JSON object"))
        return result


def connect(base_url: str | None = None, *, timeout: float = 3.0,
            token: str | None = None) -> ApexBridge:
    """Create a bridge, defaulting to the local APEX studio endpoint."""
    return ApexBridge(base_url, timeout=timeout, token=token)


def status(base_url: str | None = None, *, timeout: float = 3.0) -> Result[dict[str, Any]]:
    return connect(base_url, timeout=timeout).status()


def personas(base_url: str | None = None, *, timeout: float = 3.0) -> Result[list[dict[str, Any]]]:
    return connect(base_url, timeout=timeout).personas()


def run_task(task: str, *, approved: bool = False, approval_token: str | None = None,
             base_url: str | None = None, timeout: float = 3.0,
             parameters: dict[str, Any] | None = None) -> Result[dict[str, Any]]:
    return connect(base_url, timeout=timeout).run_task(
        task, approved=approved, approval_token=approval_token, parameters=parameters
    )
