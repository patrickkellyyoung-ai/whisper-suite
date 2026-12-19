"""Persist per-model ATLAS sampling profiles and build chat request options."""
from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class SamplerPreset:
    temperature: float
    top_p: float
    max_tokens: int
    json_mode: bool = False

    def request_options(self) -> dict:
        options = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            options["response_format"] = {"type": "json_object"}
        return options


PRESETS = MappingProxyType({
    "coding": SamplerPreset(0.2, 0.9, 2048),
    "roleplay": SamplerPreset(0.9, 0.95, 1536),
    "json": SamplerPreset(0.0, 1.0, 1024, json_mode=True),
    "fast": SamplerPreset(0.3, 0.85, 256),
})


class ModelSamplerProfiles:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS atlas_sampler_profiles "
                "(model TEXT PRIMARY KEY NOT NULL, preset TEXT NOT NULL)"
            )

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    @staticmethod
    def _validate_model(model: str) -> None:
        if not isinstance(model, str) or not model or model != model.strip():
            raise ValueError("model must be a nonempty ID with no surrounding whitespace")

    def assign(self, model: str, preset: str) -> None:
        self._validate_model(model)
        if preset not in PRESETS:
            raise ValueError(f"Unknown sampler preset: {preset!r}")
        with self._connect() as db:
            db.execute(
                "INSERT INTO atlas_sampler_profiles VALUES (?, ?) "
                "ON CONFLICT(model) DO UPDATE SET preset=excluded.preset",
                (model, preset),
            )

    def clear(self, model: str) -> bool:
        self._validate_model(model)
        with self._connect() as db:
            result = db.execute("DELETE FROM atlas_sampler_profiles WHERE model=?", (model,))
            return result.rowcount == 1

    def resolve(self, model: str) -> SamplerPreset | None:
        """Return None for an unconfigured model so server defaults still apply."""
        self._validate_model(model)
        with self._connect() as db:
            row = db.execute("SELECT preset FROM atlas_sampler_profiles WHERE model=?", (model,)).fetchone()
        if row is None:
            return None
        if row[0] not in PRESETS:
            raise ValueError(f"Stored sampler preset is invalid for {model!r}: {row[0]!r}")
        return PRESETS[row[0]]


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_077_sampler_presets.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-077-R2 SAMPLER PRESETS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
