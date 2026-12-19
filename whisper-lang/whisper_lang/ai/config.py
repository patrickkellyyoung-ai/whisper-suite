"""Typed, read-only [ai] whisper.toml configuration and provider routing.

Absent [ai] uses local ATLAS defaults; missing/unreadable manifests still raise.
Unknown AI keys and invalid types fail explicitly. Local privacy requires both
a local provider and a literal loopback/localhost URL; configuration never sends
a request or reads credentials. Request options do not impose a provider timeout
by themselves: the caller must pass timeout to its transport.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataclasses import asdict, dataclass, fields, replace
import ipaddress
import math
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

from whisper_lang.ai.privacy_policy import is_local_model
from whisper_lang.ai.provider_router import DEFAULT_PROVIDERS, ProviderConfig, ProviderRouter
from whisper_lang.stdlib.data_formats import to_value, toml_emit

__all__ = ["AIConfig", "AIConfigError", "AIDisabledError", "parse_config", "load_config", "from_mapping"]


class AIConfigError(ValueError):
    pass


class AIDisabledError(RuntimeError):
    pass


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AIConfigError(f"ai.{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise AIConfigError(f"ai.{name} is outside the finite range") from exc
    if not math.isfinite(number) or number < 0 or positive and number == 0:
        raise AIConfigError(f"ai.{name} must be a finite {'positive' if positive else 'nonnegative'} number")
    return number


def _url(value):
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise AIConfigError("ai.base_url must be an HTTP(S) URL")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise AIConfigError("ai.base_url is invalid") from exc
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or port == 0):
        raise AIConfigError("ai.base_url must be HTTP(S) without credentials, query or fragment")
    return parsed.hostname


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class AIConfig:
    enabled: bool = True
    provider: str = "atlas"
    model: str | None = None
    base_url: str | None = None
    max_tokens: int = 512
    temperature: float = 0.2
    timeout: float = 30.0
    privacy: str = "local"

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise AIConfigError("ai.enabled must be bool")
        if not isinstance(self.provider, str) or self.provider not in DEFAULT_PROVIDERS:
            raise AIConfigError("ai.provider must name a registered built-in provider")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()
                                       or any(ord(c) < 32 for c in self.model)):
            raise AIConfigError("ai.model must be a nonempty string without control characters")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise AIConfigError("ai.max_tokens must be a positive integer")
        temperature = _number(self.temperature, "temperature")
        if temperature > 2:
            raise AIConfigError("ai.temperature must be from 0 to 2")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "timeout", _number(self.timeout, "timeout", positive=True))
        if self.privacy not in ("local", "any"):
            raise AIConfigError("ai.privacy must be local or any")
        host = _url(self.base_url if self.base_url is not None else DEFAULT_PROVIDERS[self.provider].base_url)
        if self.privacy == "local" and (not is_local_model(self.provider + ":") or not _loopback(host)):
            raise AIConfigError("local AI privacy requires a local provider at a loopback URL")

    def with_overrides(self, **options):
        unknown = set(options) - _FIELDS
        if unknown:
            raise AIConfigError("unknown AI keys: " + ", ".join(sorted(unknown)))
        return replace(self, **options)

    def build_router(self):
        if not self.enabled:
            raise AIDisabledError("AI is disabled by whisper.toml")
        router = ProviderRouter(default_provider=self.provider)
        if self.base_url is not None:
            current = router.providers[self.provider]
            router.register(ProviderConfig(current.name, self.base_url, current.default_model, current.api_style))
        return router

    def resolve(self):
        router = self.build_router()
        return router.route(self.provider if self.model is None else self.provider + ":" + self.model)

    def request_options(self):
        _, model = self.resolve()
        return {"model": model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "timeout": self.timeout}

    def to_toml(self):
        data = {name: value for name, value in asdict(self).items() if value is not None}
        result = toml_emit(to_value({"ai": data}))
        if not result.ok:
            raise AIConfigError("AI configuration cannot be emitted as TOML")
        return result.value.text


_FIELDS = frozenset(field.name for field in fields(AIConfig))


def from_mapping(document, *, overrides=None):
    if not isinstance(document, dict):
        raise AIConfigError("manifest must be a TOML mapping")
    section = document.get("ai", {})
    if not isinstance(section, dict):
        raise AIConfigError("[ai] must be a TOML table")
    if not all(isinstance(key, str) for key in section):
        raise AIConfigError("AI keys must be strings")
    unknown = set(section) - _FIELDS
    if unknown:
        raise AIConfigError("unknown AI keys: " + ", ".join(sorted(unknown)))
    config = AIConfig(**section)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise AIConfigError("AI overrides must be a mapping")
        config = config.with_overrides(**overrides)
    return config


def parse_config(text, *, overrides=None):
    if not isinstance(text, str):
        raise AIConfigError("manifest text must be str")
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise AIConfigError(f"invalid whisper.toml: {exc}") from exc
    return from_mapping(document, overrides=overrides)


def load_config(path="whisper.toml", *, overrides=None):
    target = Path(path)
    if target.is_dir():
        target = target / "whisper.toml"
    return parse_config(target.read_text(encoding="utf-8"), overrides=overrides)


EXPORTS = {name: globals()[name] for name in __all__}


def main():
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_373_ai_config.py"), "-q"])
    if result == 0:
        print("WHISP373_AI_CONFIG_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
