"""Named model execution profiles (ATLAS-005).

An ExecutionProfile describes how a model should run: device policy, context
length, batch limit, KV-cache dtype, and sampling defaults. Profiles persist as
JSON and attach to a model through a ProfileRegistry that lives in its own
directory. Attaching never writes to the model's source files.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

DEVICE_POLICIES = ("cpu", "cuda", "auto")
KV_DTYPES = ("float16", "bfloat16", "float32", "int8")


@dataclass
class ExecutionProfile:
    name: str
    device_policy: str = "auto"
    context_len: int = 2048
    batch_limit: int = 1
    kv_dtype: str = "float16"
    sampling: dict[str, Any] = field(default_factory=lambda: {"temperature": 0.0, "top_p": 1.0})
    gpu_layers: Optional[int] = None
    gpu_split: Optional[list[float]] = None
    gpu_devices: Optional[list[str]] = None
    expert_cache_mb: int = 0

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("profile name must be a non-empty string")
        if self.device_policy not in DEVICE_POLICIES:
            raise ValueError(f"device_policy must be one of {DEVICE_POLICIES}")
        if self.kv_dtype not in KV_DTYPES:
            raise ValueError(f"kv_dtype must be one of {KV_DTYPES}")
        if self.context_len <= 0:
            raise ValueError("context_len must be positive")
        if self.batch_limit <= 0:
            raise ValueError("batch_limit must be positive")
        self._offload_overrides()
        if self.device_policy == "cpu" and (
            self.gpu_layers not in (None, 0) or self.gpu_split is not None or self.gpu_devices is not None
        ):
            raise ValueError("CPU device policy conflicts with GPU offload overrides")

    def _offload_overrides(self):
        from atlas.offload.user_overrides import OffloadOverrides
        return OffloadOverrides(gpu_layers=self.gpu_layers, gpu_split=self.gpu_split,
                                gpu_devices=self.gpu_devices, expert_cache_mb=self.expert_cache_mb)

    def plan_offload(self, total_layers: int, available_devices: list[str]) -> dict:
        from atlas.offload.user_overrides import apply_offload_overrides
        if self.device_policy == "cpu":
            available_devices = []
        elif self.device_policy == "cuda" and not available_devices:
            raise ValueError("CUDA device policy requires an available GPU")
        return apply_offload_overrides(total_layers, self._offload_overrides(), available_devices)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExecutionProfile":
        return cls(**data)

    def save(self, path: os.PathLike | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: os.PathLike | str) -> "ExecutionProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class ProfileRegistry:
    """Attaches named profiles to models without modifying model files.

    Bindings are stored in ``registry_dir/<model-key>.json``. The model is only
    read (its path is used as a key), never written.
    """

    def __init__(self, registry_dir: os.PathLike | str) -> None:
        self.registry_dir = Path(registry_dir)

    def _binding_file(self, model_path: os.PathLike | str) -> Path:
        key = Path(model_path).resolve().as_posix().replace("/", "__").replace(":", "_")
        return self.registry_dir / f"{key}.json"

    def _read(self, model_path: os.PathLike | str) -> dict[str, Any]:
        f = self._binding_file(model_path)
        if not f.exists():
            return {"model": Path(model_path).resolve().as_posix(), "profiles": {}}
        return json.loads(f.read_text(encoding="utf-8"))

    def _write(self, model_path: os.PathLike | str, data: dict[str, Any]) -> None:
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._binding_file(model_path).write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    def attach(self, model_path: os.PathLike | str, profile: ExecutionProfile) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model not found: {model_path}")
        data = self._read(model_path)
        data["profiles"][profile.name] = profile.to_dict()
        self._write(model_path, data)

    def get(self, model_path: os.PathLike | str, name: str) -> Optional[ExecutionProfile]:
        entry = self._read(model_path)["profiles"].get(name)
        return ExecutionProfile.from_dict(entry) if entry else None

    def list_profiles(self, model_path: os.PathLike | str) -> list[str]:
        return sorted(self._read(model_path)["profiles"])


# --- ATLAS-213: Profile-driven placement override (--gpu-layers, --split) ---
from dataclasses import dataclass as _dataclass
from typing import Optional as _Optional


@_dataclass
class PlacementOverride:
    """Explicit user override for GPU layer count and multi-GPU split ratio."""

    gpu_layers: _Optional[int] = None
    split: _Optional[list[float]] = None


def apply_placement_override(
    total_layers: int,
    override: _Optional[PlacementOverride] = None,
) -> dict[str, object]:
    """Compute layer placement honoring explicit --gpu-layers and --split overrides."""
    if total_layers < 0:
        raise ValueError("total_layers must be >= 0")
    if override is None:
        return {"gpu_layers": total_layers, "cpu_layers": 0, "split": [1.0]}

    gpu_layers = total_layers if override.gpu_layers is None else max(0, min(total_layers, override.gpu_layers))
    cpu_layers = total_layers - gpu_layers

    if override.split:
        total_w = sum(override.split)
        if total_w <= 0:
            raise ValueError("split weights must sum to > 0")
        norm_split = [round(w / total_w, 4) for w in override.split]
    else:
        norm_split = [1.0]

    return {
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "split": norm_split,
    }


def main() -> int:
    plan = apply_placement_override(32, PlacementOverride(gpu_layers=20, split=[0.5, 0.5]))
    assert plan["gpu_layers"] == 20
    assert plan["cpu_layers"] == 12
    assert plan["split"] == [0.5, 0.5]
    print("PROFILE_PLACEMENT_OVERRIDE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
