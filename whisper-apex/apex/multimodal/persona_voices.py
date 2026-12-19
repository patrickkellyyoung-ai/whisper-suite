"""Per-persona voice profiles for APEX multimodal output (APEX2-094).

Each persona gets a ``VoiceProfile``: a voice ID chosen from the voices the
local TTS engine actually reports, a pitch shift in semitones, and a speaking
rate multiplier. ``VoiceRegistry`` stores one profile per persona, falls back
to a default profile for unknown personas, and round-trips through plain
dicts so profiles can be saved in the workspace.

Values are validated on the way in. Pitch and rate outside their ranges are
rejected rather than clamped, so a bad setting is visible to the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

PITCH_RANGE_ST = (-12.0, 12.0)   # semitones
RATE_RANGE = (0.5, 2.0)          # multiplier on the engine's base rate


class VoiceError(ValueError):
    """Raised for an unknown voice or an out-of-range setting."""


@dataclass(frozen=True)
class VoiceProfile:
    voice_id: str
    pitch_st: float = 0.0
    rate: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"voice_id": self.voice_id, "pitch_st": self.pitch_st, "rate": self.rate}


def _check_range(name: str, value: Any, bounds: tuple[float, float]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VoiceError(f"{name} must be a number")
    value = float(value)
    lo, hi = bounds
    if value != value or not lo <= value <= hi:
        raise VoiceError(f"{name}={value} outside [{lo}, {hi}]")
    return value


def make_profile(voice_id: str, available: Iterable[str],
                 pitch_st: Any = 0.0, rate: Any = 1.0) -> VoiceProfile:
    """Build a profile, checking the voice exists and the numbers are in range."""
    voices = set(available)
    if not isinstance(voice_id, str) or voice_id not in voices:
        raise VoiceError(f"unknown voice {voice_id!r}")
    return VoiceProfile(
        voice_id=voice_id,
        pitch_st=_check_range("pitch_st", pitch_st, PITCH_RANGE_ST),
        rate=_check_range("rate", rate, RATE_RANGE),
    )


class VoiceRegistry:
    def __init__(self, available: Iterable[str], default: VoiceProfile | None = None) -> None:
        self._available = tuple(dict.fromkeys(available))
        if not self._available:
            raise VoiceError("the engine reports no voices")
        self._default = default or VoiceProfile(voice_id=self._available[0])
        if self._default.voice_id not in self._available:
            raise VoiceError("default profile uses a voice the engine does not have")
        self._profiles: dict[str, VoiceProfile] = {}

    @property
    def available(self) -> tuple[str, ...]:
        return self._available

    def assign(self, persona: str, voice_id: str, pitch_st: Any = 0.0, rate: Any = 1.0) -> VoiceProfile:
        if not persona or not persona.strip():
            raise VoiceError("persona name is required")
        profile = make_profile(voice_id, self._available, pitch_st, rate)
        self._profiles[persona] = profile
        return profile

    def profile_for(self, persona: str) -> VoiceProfile:
        """The persona's profile, or the default when none is assigned."""
        return self._profiles.get(persona, self._default)

    def unassign(self, persona: str) -> bool:
        return self._profiles.pop(persona, None) is not None

    def personas(self) -> list[str]:
        return sorted(self._profiles)

    def export(self) -> dict[str, dict[str, Any]]:
        return {name: p.to_dict() for name, p in sorted(self._profiles.items())}

    def load(self, data: Mapping[str, Mapping[str, Any]]) -> list[str]:
        """Load profiles from ``export()`` output. Bad entries are skipped and reported."""
        rejected = []
        loaded: dict[str, VoiceProfile] = {}
        for persona, raw in data.items():
            try:
                loaded[persona] = make_profile(
                    raw.get("voice_id"), self._available,
                    raw.get("pitch_st", 0.0), raw.get("rate", 1.0))
            except (VoiceError, AttributeError):
                rejected.append(persona)
        self._profiles.update(loaded)
        return rejected
