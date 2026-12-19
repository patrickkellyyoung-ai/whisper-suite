"""WHISP-344: Unified AI provider router (ATLAS default, Ollama, llama.cpp, OpenAI-compat)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    default_model: str
    api_style: str  # "atlas" | "ollama" | "openai"


DEFAULT_PROVIDERS: Dict[str, ProviderConfig] = {
    "atlas": ProviderConfig("atlas", "http://127.0.0.1:8787/v1", "atlas-default", "atlas"),
    "ollama": ProviderConfig("ollama", "http://127.0.0.1:11434/api/generate", "llama3.2", "ollama"),
    "llamacpp": ProviderConfig("llamacpp", "http://127.0.0.1:8080/v1", "local-gguf", "openai"),
    "openai": ProviderConfig("openai", "https://api.openai.com/v1", "gpt-4o-mini", "openai"),
}


class ProviderRouter:
    """Routes model/provider specs (e.g. 'ollama:llama3.2') to normalized ProviderConfig."""

    def __init__(self, default_provider: str = "atlas") -> None:
        self.providers: Dict[str, ProviderConfig] = dict(DEFAULT_PROVIDERS)
        self.default_provider = default_provider

    def register(self, cfg: ProviderConfig) -> None:
        self.providers[cfg.name] = cfg

    def route(self, spec: str | None = None) -> tuple[ProviderConfig, str]:
        if not spec:
            cfg = self.providers[self.default_provider]
            return cfg, cfg.default_model
        if ":" in spec:
            prov_name, model = spec.split(":", 1)
            if prov_name in self.providers:
                return self.providers[prov_name], model or self.providers[prov_name].default_model
        if spec in self.providers:
            cfg = self.providers[spec]
            return cfg, cfg.default_model
        cfg = self.providers[self.default_provider]
        return cfg, spec
