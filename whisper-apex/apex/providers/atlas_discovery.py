"""ATLAS model discovery and live registry synchronization for Whisper APEX (APEX-012).

Connects to a Whisper ATLAS HTTP server (default ``http://127.0.0.1:11435``),
fetches registered models (``GET /v1/atlas/models`` with fallback to ``GET /v1/models``),
tracks additions/removals/load-status changes across refreshes, and maps each
model to ``ProviderCapabilities``.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from apex.contracts import ApexError, ProviderCapabilities


@dataclass
class AtlasModelRecord:
    alias: str
    model_id: str
    format: str = "unknown"
    size_bytes: int = 0
    path: str = ""
    available: bool = True
    loaded: bool = False
    device: str | None = None
    dtype: str | None = None
    vram_mb: float = 0.0
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)


@dataclass
class DiscoveryDiff:
    added: list[str]
    removed: list[str]
    changed: list[str]
    total: int


class AtlasModelDiscovery:
    """Polls Whisper ATLAS for registered models and tracks live registry changes."""

    def __init__(self, base_url: str = "http://127.0.0.1:11435", timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._models: dict[str, AtlasModelRecord] = {}

    def _get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ApexError(
                "ATLAS_HTTP_ERROR",
                f"ATLAS returned HTTP {exc.code} for {path}",
                recoverable=exc.code >= 500,
                cause=str(exc),
            ) from exc
        except Exception as exc:
            raise ApexError(
                "ATLAS_UNREACHABLE",
                f"Unable to reach ATLAS at {self.base_url}{path}",
                recoverable=True,
                cause=str(exc),
            ) from exc

    @staticmethod
    def _infer_capabilities(raw: dict[str, Any]) -> ProviderCapabilities:
        fmt = str(raw.get("format", "")).lower()
        alias = str(raw.get("alias") or raw.get("id") or "").lower()
        supports_vision = any(k in alias for k in ("vl", "vision", "llava", "gemma-4", "gemma4"))
        ctx = 32768 if any(k in alias for k in ("qwen", "gemma", "deepseek", "mistral")) else 8192
        return ProviderCapabilities(
            context_length=ctx,
            supports_streaming=True,
            supports_tools=True,
            supports_structured_output=fmt in ("gguf", "safetensors_dir", "safetensors"),
            supports_vision=supports_vision,
            is_local=True,
        )

    def refresh(self) -> DiscoveryDiff:
        """Fetch current ATLAS registry and return added/removed/changed aliases."""
        raw_items: list[dict[str, Any]] = []
        try:
            payload = self._get_json("/v1/atlas/models")
            raw_items = list(payload.get("models") or [])
        except ApexError as exc:
            if exc.code == "ATLAS_HTTP_ERROR":
                payload = self._get_json("/v1/models")
                raw_items = [
                    {"alias": m.get("id", ""), "model_id": m.get("id", ""), "available": True}
                    for m in (payload.get("data") or [])
                ]
            else:
                raise

        next_map: dict[str, AtlasModelRecord] = {}
        for item in raw_items:
            alias = str(item.get("alias") or item.get("model_id") or item.get("id") or "").strip()
            if not alias:
                continue
            next_map[alias] = AtlasModelRecord(
                alias=alias,
                model_id=str(item.get("model_id") or alias),
                format=str(item.get("format") or "unknown"),
                size_bytes=int(item.get("size_bytes") or 0),
                path=str(item.get("path") or ""),
                available=bool(item.get("available", True)),
                loaded=bool(item.get("loaded", False)),
                device=item.get("device"),
                dtype=item.get("dtype"),
                vram_mb=float(item.get("vram_mb") or 0.0),
                capabilities=self._infer_capabilities(item),
            )

        prev_keys = set(self._models.keys())
        next_keys = set(next_map.keys())
        added = sorted(next_keys - prev_keys)
        removed = sorted(prev_keys - next_keys)
        changed = sorted(
            k for k in (prev_keys & next_keys)
            if (
                self._models[k].loaded != next_map[k].loaded
                or self._models[k].available != next_map[k].available
                or self._models[k].device != next_map[k].device
            )
        )
        self._models = next_map
        return DiscoveryDiff(added=added, removed=removed, changed=changed, total=len(next_map))

    def list_models(self, *, available_only: bool = False) -> list[AtlasModelRecord]:
        items = list(self._models.values())
        if available_only:
            items = [m for m in items if m.available]
        return sorted(items, key=lambda m: m.alias)

    def get_model(self, alias: str) -> AtlasModelRecord | None:
        return self._models.get(alias)
