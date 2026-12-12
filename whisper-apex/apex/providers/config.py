"""ATLAS-008: Provider configuration for Whisper APEX.

Manages provider-specific configuration including connection settings,
authentication, timeouts, and model-specific overrides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ProviderConfig:
    """Configuration for a single provider."""

    name: str
    base_url: str = ""
    api_key: Optional[str] = None
    timeout_seconds: float = 30.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    model_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_model_config(self, model_id: str) -> dict[str, Any]:
        """Get model-specific configuration overrides."""
        return self.model_overrides.get(model_id, {})

    def set_model_config(self, model_id: str, config: dict[str, Any]) -> None:
        """Set model-specific configuration overrides."""
        self.model_overrides[model_id] = config


class ProviderConfigRegistry:
    """Registry for managing provider configurations."""

    def __init__(self) -> None:
        self._configs: dict[str, ProviderConfig] = {}

    def register(self, config: ProviderConfig) -> None:
        """Register or update a provider configuration."""
        self._configs[config.name] = config

    def get(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get configuration for a provider by name."""
        return self._configs.get(provider_name)

    def list_providers(self) -> list[str]:
        """Return all registered provider names."""
        return sorted(self._configs.keys())

    def remove(self, provider_name: str) -> bool:
        """Remove a provider configuration. Returns True if existed."""
        if provider_name in self._configs:
            del self._configs[provider_name]
            return True
        return False

    def __len__(self) -> int:
        return len(self._configs)

    def __contains__(self, provider_name: str) -> bool:
        return provider_name in self._configs


# Default registry instance
default_config_registry = ProviderConfigRegistry()

__all__ = [
    "ProviderConfig",
    "ProviderConfigRegistry",
    "default_config_registry",
]
