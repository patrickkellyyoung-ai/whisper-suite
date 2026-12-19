"""First-run hardware and provider setup wizard for APEX Studio (APEX2-110).

The wizard turns hardware facts into a configuration:

1. ``recommend_tier`` maps usable VRAM (or RAM when there is no GPU) to a model
   tier, with headroom kept for the KV cache.
2. ``choose_provider`` picks local inference when a tier is viable, otherwise
   a cloud provider the user has enabled. It never selects a provider the user
   has not allowed.
3. ``run_wizard`` combines the answers into a ``SetupConfig``, validates it,
   and returns a list of human-readable checks.

Hardware facts come from an injected ``probe`` callable returning a mapping, so
the wizard runs the same on any machine and is fully testable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

# (minimum usable GB, tier name), highest first. Usable GB = total minus headroom.
TIERS: tuple[tuple[float, str], ...] = (
    (24.0, "large-32b"),
    (12.0, "medium-14b"),
    (8.0, "small-9b"),
    (4.0, "tiny-4b"),
)
KV_HEADROOM_FRACTION = 0.20
CPU_RAM_MIN_GB = 16.0  # below this, only the tiny tier is offered on CPU
PROVIDERS = ("local", "cloud")


class SetupError(ValueError):
    """Raised when inputs are missing or inconsistent."""


@dataclass(frozen=True)
class Hardware:
    gpu_name: str | None
    vram_gb: float
    ram_gb: float


@dataclass(frozen=True)
class SetupConfig:
    tier: str | None
    provider: str
    cloud_provider: str | None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)


def read_hardware(probe: Callable[[], Mapping[str, Any]]) -> Hardware:
    """Build ``Hardware`` from a probe result. Missing or negative numbers are errors."""
    data = probe()
    if not isinstance(data, Mapping):
        raise SetupError("probe must return a mapping")
    ram = data.get("ram_gb")
    vram = data.get("vram_gb", 0.0)
    for name, value in (("ram_gb", ram), ("vram_gb", vram)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SetupError(f"{name} must be a number")
        if value < 0:
            raise SetupError(f"{name} cannot be negative")
    if ram is None:
        raise SetupError("probe did not report ram_gb")
    gpu = data.get("gpu_name")
    if gpu is not None and not isinstance(gpu, str):
        raise SetupError("gpu_name must be a string or None")
    return Hardware(gpu_name=gpu, vram_gb=float(vram), ram_gb=float(ram))


def recommend_tier(hw: Hardware) -> str | None:
    """Largest tier whose requirement fits in the usable memory, or None."""
    if hw.vram_gb > 0:
        usable = hw.vram_gb * (1.0 - KV_HEADROOM_FRACTION)
        for needed, name in TIERS:
            if usable >= needed:
                return name
        return None
    if hw.ram_gb < CPU_RAM_MIN_GB:
        return "tiny-4b" if hw.ram_gb >= 8.0 else None
    return "small-9b"


def choose_provider(tier: str | None, allowed_cloud: Sequence[str] = ()) -> tuple[str, str | None, str]:
    """Return (provider, cloud_provider, reason). Local first; cloud only when allowed."""
    if tier is not None:
        return "local", None, f"local inference fits tier {tier}"
    cloud = [c for c in allowed_cloud if c]
    if not cloud:
        raise SetupError("no local tier fits and no cloud provider is enabled")
    return "cloud", cloud[0], f"no local tier fits; using enabled cloud provider {cloud[0]}"


def run_wizard(probe: Callable[[], Mapping[str, Any]],
               allowed_cloud: Sequence[str] = ()) -> SetupConfig:
    hw = read_hardware(probe)
    tier = recommend_tier(hw)
    provider, cloud, reason = choose_provider(tier, allowed_cloud)
    notes = [reason]
    if hw.vram_gb > 0:
        notes.append(f"GPU {hw.gpu_name or 'unnamed'} with {hw.vram_gb:.1f} GB VRAM")
    else:
        notes.append(f"no GPU detected; {hw.ram_gb:.1f} GB RAM")
    config = SetupConfig(tier=tier, provider=provider, cloud_provider=cloud, notes=tuple(notes))
    validate(config)
    return config


def validate(config: SetupConfig) -> None:
    if config.provider not in PROVIDERS:
        raise SetupError(f"unknown provider {config.provider!r}")
    if config.provider == "local" and config.tier is None:
        raise SetupError("local provider needs a model tier")
    if config.provider == "local" and config.cloud_provider is not None:
        raise SetupError("local provider must not name a cloud provider")
    if config.provider == "cloud" and not config.cloud_provider:
        raise SetupError("cloud provider needs a named provider")
