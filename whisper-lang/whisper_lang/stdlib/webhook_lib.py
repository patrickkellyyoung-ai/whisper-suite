"""HMAC-SHA256 signed JSON webhooks with exact-wire verification and bounded HTTP."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from whisper_lang.stdlib.crypto_v2 import constant_time_eq, hmac_sign_hex

__all__ = ["SignedWebhook", "WebhookResponse", "WebhookError", "sign", "verify", "receive", "send"]
SIGNATURE_HEADER = "X-Whisper-Signature"


class WebhookError(Exception):
    def __init__(self, code: str, message: str, *, status: int | None = None, body: bytes = b""):
        self.code, self.status, self.body = code, status, body
        super().__init__(message)


@dataclass(frozen=True)
class SignedWebhook:
    body: bytes
    signature: str

    @property
    def headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json; charset=utf-8", SIGNATURE_HEADER: self.signature}


@dataclass(frozen=True)
class WebhookResponse:
    status: int
    body: bytes


def _secret(secret: str | bytes) -> bytes:
    if not isinstance(secret, (str, bytes)) or not secret:
        raise WebhookError("INVALID_SECRET", "secret must be nonempty str or bytes")
    return secret.encode("utf-8") if isinstance(secret, str) else secret


def _bound(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise WebhookError("INVALID_INPUT", f"{name} must be a positive integer")


def _wire(body: bytes, max_bytes: int) -> None:
    _bound("max_bytes", max_bytes)
    if not isinstance(body, bytes):
        raise WebhookError("INVALID_INPUT", "wire body must be bytes")
    if len(body) > max_bytes:
        raise WebhookError("PAYLOAD_TOO_LARGE", "webhook body exceeds max_bytes")


def sign(payload: dict, secret: str | bytes, *, max_bytes: int = 1_048_576) -> SignedWebhook:
    key = _secret(secret)
    if not isinstance(payload, dict) or not all(isinstance(name, str) for name in payload):
        raise WebhookError("INVALID_JSON", "payload must be a JSON object with string keys")
    try:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise WebhookError("INVALID_JSON", "payload must contain finite JSON data") from error
    _wire(raw, max_bytes)
    return SignedWebhook(raw, "sha256=" + hmac_sign_hex(key, raw))


def verify(body: bytes, signature: str, secret: str | bytes, *, max_bytes: int = 1_048_576) -> bool:
    """Compare exact wire bytes, not parsed/reformatted JSON. This does not prevent replay."""
    _wire(body, max_bytes)
    key = _secret(secret)
    if not isinstance(signature, str) or not re.fullmatch(r"sha256=[0-9a-f]{64}", signature):
        raise WebhookError("INVALID_SIGNATURE", "expected sha256= followed by 64 lowercase hex digits")
    return constant_time_eq("sha256=" + hmac_sign_hex(key, body), signature)


def _invalid_constant(value: str):
    raise WebhookError("INVALID_JSON", f"nonfinite JSON constant {value}")


def receive(body: bytes, signature: str, secret: str | bytes, *, max_bytes: int = 1_048_576) -> dict:
    if not verify(body, signature, secret, max_bytes=max_bytes):
        raise WebhookError("SIGNATURE_MISMATCH", "webhook signature does not match the wire body")
    try:
        payload = json.loads(body.decode("utf-8"), parse_constant=_invalid_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WebhookError("INVALID_JSON", "authenticated body is not valid UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise WebhookError("INVALID_JSON", "authenticated payload must be a JSON object")
    return payload


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise WebhookError("REDIRECT_REFUSED", "signed webhooks never follow redirects", status=code)


def _response_body(response, max_bytes: int) -> bytes:
    data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise WebhookError("RESPONSE_TOO_LARGE", "webhook response exceeds max_response_bytes")
    return data


def send(url: str, payload: dict, secret: str | bytes, *, timeout: float = 10,
         max_bytes: int = 1_048_576, max_response_bytes: int = 1_048_576) -> WebhookResponse:
    if not isinstance(url, str):
        raise WebhookError("INVALID_URL", "webhook URL must be a string")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None or parts.fragment:
        raise WebhookError("INVALID_URL", "use an absolute HTTP(S) URL without userinfo or fragment")
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or
            not math.isfinite(timeout) or timeout <= 0):
        raise WebhookError("INVALID_INPUT", "timeout must be a finite positive number")
    _bound("max_response_bytes", max_response_bytes)
    signed = sign(payload, secret, max_bytes=max_bytes)
    request = urllib.request.Request(url, data=signed.body, headers=signed.headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            return WebhookResponse(response.status, _response_body(response, max_response_bytes))
    except urllib.error.HTTPError as error:
        with error:
            body = _response_body(error, max_response_bytes)
        raise WebhookError("HTTP_ERROR", f"webhook rejected with HTTP {error.code}",
                           status=error.code, body=body) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise WebhookError("NETWORK_ERROR", "webhook transport failed") from error


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_334_webhook.py"), "-q"])
    if result == 0:
        print("WHISP_334_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
