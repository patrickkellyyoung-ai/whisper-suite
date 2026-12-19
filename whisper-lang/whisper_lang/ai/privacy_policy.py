"""WHISP-351: Multi-model fallback & local-only privacy policy (`privacy="local"`)."""

from __future__ import annotations

from typing import Callable, List, Sequence


LOCAL_PROVIDERS = {"atlas", "ollama", "llamacpp", "local"}


class PrivacyViolationError(PermissionError):
    """Raised when a remote provider is requested under privacy='local'."""


def is_local_model(model_spec: str) -> bool:
    prefix = model_spec.split(":", 1)[0].strip().lower()
    return prefix in LOCAL_PROVIDERS or ":" not in model_spec


def execute_with_fallback(
    candidates: Sequence[str],
    invoker: Callable[[str], str],
    privacy: str = "any",
) -> tuple[str, str]:
    """Try candidate models in order, enforcing privacy='local' if set."""
    errors: List[str] = []
    for spec in candidates:
        if privacy == "local" and not is_local_model(spec):
            continue
        try:
            return spec, invoker(spec)
        except Exception as exc:
            errors.append(f"{spec}: {exc}")
    if privacy == "local" and all(not is_local_model(c) for c in candidates):
        raise PrivacyViolationError("No local model allowed under privacy='local'")
    raise RuntimeError("All candidate models failed: " + "; ".join(errors))
