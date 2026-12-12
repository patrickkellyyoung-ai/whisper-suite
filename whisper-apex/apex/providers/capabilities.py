"""ATLAS-007: Provider capability registry for Whisper APEX.

Maintains a registry of model providers and their capabilities,
integrating with the Day-0 ProviderCapabilities contract from apex.contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from apex.contracts import ProviderCapabilities


@dataclass
class ProviderCapabilityEntry:
    """A single provider capability registration."""

    provider_name: str
    model_id: str
    capabilities: ProviderCapabilities
    metadata: dict[str, Any] = field(default_factory=dict)


class ProviderCapabilityRegistry:
    """Registry that maps (provider, model) pairs to their capabilities."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], ProviderCapabilityEntry] = {}

    def register(
        self,
        provider_name: str,
        model_id: str,
        capabilities: ProviderCapabilities,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Register or update capabilities for a provider/model pair."""
        key = (provider_name, model_id)
        self._entries[key] = ProviderCapabilityEntry(
            provider_name=provider_name,
            model_id=model_id,
            capabilities=capabilities,
            metadata=metadata or {},
        )

    def get(self, provider_name: str, model_id: str) -> Optional[ProviderCapabilities]:
        """Return capabilities for a provider/model pair, or None if unregistered."""
        entry = self._entries.get((provider_name, model_id))
        return entry.capabilities if entry is not None else None

    def list_providers(self) -> list[str]:
        """Return all registered provider names."""
        return sorted({entry.provider_name for entry in self._entries.values()})

    def list_models(self, provider_name: str) -> list[str]:
        """Return all model IDs registered for a given provider."""
        return sorted(
            entry.model_id
            for entry in self._entries.values()
            if entry.provider_name == provider_name
        )

    def all_entries(self) -> list[ProviderCapabilityEntry]:
        """Return all registered capability entries."""
        return list(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self._entries


# Default registry instance for convenience
default_registry = ProviderCapabilityRegistry()

__all__ = [
    "ProviderCapabilityEntry",
    "ProviderCapabilityRegistry",
    "default_registry",
]
