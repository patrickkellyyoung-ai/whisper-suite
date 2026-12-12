"""APEX-006: Universal model-provider interface.

Implements provider registry and base adapter for chat, streaming, structured outputs,
tool calls, cancellation, and metadata. Follows the ModelProvider protocol from
apex.contracts.
"""

from __future__ import annotations

import abc
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from apex.contracts import (
    ChatMessage,
    GenerationResponse,
    ModelProvider,
    ProviderCapabilities,
    ToolCall,
    ToolResult,
)


@dataclass
class ProviderConfig:
    """Configuration for a provider instance."""
    name: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    timeout_s: float = 30.0
    max_retries: int = 3
    extra: dict[str, Any] = field(default_factory=dict)


class ProviderError(Exception):
    """Base exception for provider errors."""
    def __init__(self, code: str, message: str, *, recoverable: bool = False, cause: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.recoverable = recoverable
        self.cause = cause


class ProviderNotFoundError(ProviderError):
    def __init__(self, name: str):
        super().__init__("PROVIDER_NOT_FOUND", f"provider {name!r} not registered")


class ProviderUnavailableError(ProviderError):
    def __init__(self, name: str, cause: str):
        super().__init__("PROVIDER_UNAVAILABLE", f"provider {name!r} unavailable: {cause}", recoverable=True, cause=cause)


class ProviderRegistry:
    """Thread-safe registry of model providers."""

    def __init__(self):
        self._lock = threading.RLock()
        self._providers: dict[str, ModelProvider] = {}
        self._configs: dict[str, ProviderConfig] = {}

    def register(self, provider: ModelProvider, config: Optional[ProviderConfig] = None) -> None:
        """Register a provider instance."""
        with self._lock:
            if provider.name in self._providers:
                raise ValueError(f"provider {provider.name!r} already registered")
            self._providers[provider.name] = provider
            if config:
                self._configs[provider.name] = config

    def unregister(self, name: str) -> None:
        """Unregister a provider."""
        with self._lock:
            if name not in self._providers:
                raise ProviderNotFoundError(name)
            del self._providers[name]
            self._configs.pop(name, None)

    def get(self, name: str) -> ModelProvider:
        """Get a provider by name."""
        with self._lock:
            if name not in self._providers:
                raise ProviderNotFoundError(name)
            return self._providers[name]

    def get_config(self, name: str) -> Optional[ProviderConfig]:
        """Get provider configuration."""
        with self._lock:
            return self._configs.get(name)

    def list_providers(self) -> list[str]:
        """List all registered provider names."""
        with self._lock:
            return list(self._providers.keys())

    def list_models(self) -> list[dict[str, Any]]:
        """List all models across all providers."""
        with self._lock:
            models = []
            for name, provider in self._providers.items():
                try:
                    for m in provider.list_models():
                        m = dict(m)
                        m.setdefault("provider", name)
                        models.append(m)
                except Exception:
                    pass
            return models


class BaseProvider(abc.ABC):
    """Abstract base class for model providers implementing the ModelProvider protocol."""

    def __init__(self, name: str, config: Optional[ProviderConfig] = None):
        self.name = name
        self.config = config or ProviderConfig(name=name)
        self._capabilities_cache: dict[str, ProviderCapabilities] = {}

    @abc.abstractmethod
    def list_models(self) -> list[dict[str, Any]]:
        """List available models for this provider."""
        ...

    @abc.abstractmethod
    def capabilities(self, model: str) -> ProviderCapabilities:
        """Get capabilities for a specific model."""
        ...

    @abc.abstractmethod
    def generate(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> GenerationResponse:
        """Generate a single completion."""
        ...

    @abc.abstractmethod
    def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        """Stream tokens from the model."""
        ...

    def _get_capabilities(self, model: str) -> ProviderCapabilities:
        """Cached capabilities lookup."""
        if model not in self._capabilities_cache:
            self._capabilities_cache[model] = self.capabilities(model)
        return self._capabilities_cache[model]

    def supports_tools(self, model: str) -> bool:
        return self._get_capabilities(model).supports_tools

    def supports_streaming(self, model: str) -> bool:
        return self._get_capabilities(model).supports_streaming

    def supports_structured_output(self, model: str) -> bool:
        return self._get_capabilities(model).supports_structured_output

    def context_length(self, model: str) -> int:
        return self._get_capabilities(model).context_length


class MockProvider(BaseProvider):
    """Mock provider for testing that returns deterministic responses."""

    def __init__(self, name: str = "mock", config: Optional[ProviderConfig] = None):
        super().__init__(name, config)
        self._models = {
            "mock-small": {"name": "mock-small", "context_length": 4096},
            "mock-large": {"name": "mock-large", "context_length": 8192},
        }

    def list_models(self) -> list[dict[str, Any]]:
        return list(self._models.values())

    def capabilities(self, model: str) -> ProviderCapabilities:
        if model not in self._models:
            raise ProviderError("MODEL_NOT_FOUND", f"model {model!r} not available")
        return ProviderCapabilities(
            context_length=self._models[model]["context_length"],
            supports_streaming=True,
            supports_tools=True,
            supports_structured_output=False,
            supports_vision=False,
            is_local=True,
        )

    def generate(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> GenerationResponse:
        if model not in self._models:
            raise ProviderError("MODEL_NOT_FOUND", f"model {model!r} not available")

        # Deterministic response based on last message
        last = messages[-1].content if messages else ""
        content = f"[mock:{model}] echo: {last[:50]}"

        return GenerationResponse(
            content=content,
            model=model,
            provider=self.name,
            tool_calls=[],
            finish_reason="stop",
            prompt_tokens=len(last),
            completion_tokens=len(content),
            latency_ms=1.0,
        )

    def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        if model not in self._models:
            raise ProviderError("MODEL_NOT_FOUND", f"model {model!r} not available")

        last = messages[-1].content if messages else ""
        response = f"[mock:{model}] echo: {last[:50]}"
        # Stream word by word
        for word in response.split():
            yield word + " "
            time.sleep(0.001)


# Global registry instance
_global_registry: Optional[ProviderRegistry] = None
_registry_lock = threading.Lock()


def get_registry() -> ProviderRegistry:
    """Get the global provider registry."""
    global _global_registry
    with _registry_lock:
        if _global_registry is None:
            _global_registry = ProviderRegistry()
        return _global_registry


def register_provider(provider: ModelProvider, config: Optional[ProviderConfig] = None) -> None:
    """Register a provider in the global registry."""
    get_registry().register(provider, config)


def get_provider(name: str) -> ModelProvider:
    """Get a provider from the global registry."""
    return get_registry().get(name)


def list_providers() -> list[str]:
    """List all registered providers."""
    return get_registry().list_providers()


def list_all_models() -> list[dict[str, Any]]:
    """List all models across all providers."""
    return get_registry().list_models()
