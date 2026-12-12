"""APEX-015: ATLAS resource coordination.

Query `/v1/atlas/hardware` VRAM/load status so APEX avoids dispatching to
overloaded or unavailable models.
"""

from __future__ import annotations

import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any, Optional

from apex.contracts import ApexError


class ResourceError(ApexError):
    """Raised when ATLAS resource status cannot be determined or is unsafe."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        recoverable: bool = False,
        cause: Optional[str] = None,
    ):
        super().__init__(code, message, recoverable=recoverable, cause=cause)


class AtlasResourceCoordinator:
    """Coordinates model dispatch against live ATLAS hardware status.

    Wraps the `/v1/atlas/hardware` endpoint and provides a simple gate:
    `can_dispatch()` returns True only when the hardware endpoint is
    reachable, the model is registered, and VRAM/load are within limits.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11435",
        *,
        timeout_s: float = 5.0,
        max_vram_utilization: float = 0.95,
        max_load: float = 0.95,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_vram_utilization = max_vram_utilization
        self.max_load = max_load
        self._cached: Optional[dict[str, Any]] = None
        self._cached_at: float = 0.0
        self._cache_ttl_s = 2.0

    # -- HTTP -----------------------------------------------------------------

    def _fetch_hardware(self) -> dict[str, Any]:
        url = f"{self.base_url}/v1/atlas/hardware"
        request = Request(url, headers={"Accept": "application/json"}, method="GET")
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ResourceError(
                "ATLAS_HTTP_ERROR",
                f"ATLAS hardware endpoint returned HTTP {exc.code}: {detail}",
                recoverable=exc.code >= 500,
                cause=str(exc.code),
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ResourceError(
                "ATLAS_UNAVAILABLE",
                f"ATLAS hardware request failed: {exc}",
                recoverable=True,
                cause=str(exc),
            ) from exc
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ResourceError(
                "ATLAS_INVALID_RESPONSE",
                "ATLAS hardware response is not valid JSON",
                cause=str(exc),
            ) from exc
        if not isinstance(decoded, dict):
            raise ResourceError(
                "ATLAS_INVALID_RESPONSE",
                "ATLAS hardware response must be a JSON object",
            )
        return decoded

    # -- public API -----------------------------------------------------------

    def hardware_status(self, *, use_cache: bool = True) -> dict[str, Any]:
        """Return the current hardware status dict, optionally from cache."""
        now = time.monotonic()
        if use_cache and self._cached is not None and (now - self._cached_at) < self._cache_ttl_s:
            return self._cached
        status = self._fetch_hardware()
        self._cached = status
        self._cached_at = now
        return status

    def vram_utilization(self, status: Optional[dict[str, Any]] = None) -> float:
        """Overall VRAM utilization 0.0..1.0 from a hardware status dict."""
        if status is None:
            status = self.hardware_status()
        total = float(status.get("vram_total_mb") or 0)
        used = float(status.get("vram_used_mb") or 0)
        if total <= 0:
            return 0.0
        return used / total

    def load(self, status: Optional[dict[str, Any]] = None) -> float:
        """System load 0.0..1.0 from a hardware status dict."""
        if status is None:
            status = self.hardware_status()
        return float(status.get("load") or 0.0)

    def is_model_available(self, model_id: str, status: Optional[dict[str, Any]] = None) -> bool:
        """True when ``model_id`` is registered and not marked unavailable."""
        if status is None:
            status = self.hardware_status()
        models = status.get("models") or []
        for m in models:
            if isinstance(m, dict) and m.get("id") == model_id:
                # Explicit unavailable flag blocks dispatch.
                if m.get("available") is False:
                    return False
                if m.get("status") in ("unavailable", "error", "missing"):
                    return False
                return True
        return False

    def can_dispatch(self, model_id: str, status: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
        """Return (allowed, reason) for dispatching to ``model_id``.

        Blocks dispatch when:
        - hardware endpoint is unreachable / invalid (reason explains)
        - model is not registered or marked unavailable
        - VRAM utilization exceeds ``max_vram_utilization``
        - load exceeds ``max_load``
        """
        try:
            if status is None:
                status = self.hardware_status()
        except ResourceError as exc:
            return False, f"hardware status unavailable: {exc.message}"

        if not self.is_model_available(model_id, status):
            return False, f"model {model_id!r} is not available on ATLAS"

        util = self.vram_utilization(status)
        if util > self.max_vram_utilization:
            return False, (
                f"VRAM utilization {util:.1%} exceeds limit "
                f"{self.max_vram_utilization:.1%}"
            )

        load = self.load(status)
        if load > self.max_load:
            return False, f"system load {load:.1%} exceeds limit {self.max_load:.1%}"

        return True, "ok"

    def assert_can_dispatch(self, model_id: str) -> None:
        """Raise ResourceError when dispatch to ``model_id`` is blocked."""
        allowed, reason = self.can_dispatch(model_id)
        if not allowed:
            raise ResourceError(
                "DISPATCH_BLOCKED",
                f"dispatch to {model_id!r} blocked: {reason}",
                recoverable=True,
                cause=reason,
            )
