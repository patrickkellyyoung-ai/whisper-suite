"""ATLAS3-144-R2: telemetry-driven thermal and VRAM admission control."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "ATLAS3_144_R2_THERMAL_OK"


@dataclass(frozen=True)
class Telemetry:
    temperature_c: float
    memory_total_mb: int
    memory_used_mb: int

    @property
    def memory_free_mb(self) -> int:
        return self.memory_total_mb - self.memory_used_mb

    def validate(self) -> None:
        if not math.isfinite(float(self.temperature_c)) or not -20 <= self.temperature_c <= 150:
            raise ValueError("temperature_c must be finite and within -20..150")
        if self.memory_total_mb <= 0 or self.memory_used_mb < 0:
            raise ValueError("memory totals must be positive and used memory non-negative")
        if self.memory_used_mb > self.memory_total_mb:
            raise ValueError("memory_used_mb exceeds memory_total_mb")


class TelemetryProvider(Protocol):
    def snapshot(self) -> Telemetry: ...


class NvidiaSmiProvider:
    """Read physical GPU temperature and VRAM from nvidia-smi without a shell."""

    def __init__(self, executable: str | None = None, timeout_s: float = 3.0):
        located = executable or shutil.which("nvidia-smi")
        if not located:
            raise RuntimeError("nvidia-smi is not available on PATH")
        self.executable = located
        self.timeout_s = timeout_s

    def snapshot(self) -> Telemetry:
        command = [self.executable, "--query-gpu=temperature.gpu,memory.total,memory.used",
                   "--format=csv,noheader,nounits"]
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=self.timeout_s, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"nvidia-smi failed ({completed.returncode}): {completed.stderr.strip()}")
        devices = []
        for line in completed.stdout.splitlines():
            fields = [item.strip() for item in line.split(",")]
            if len(fields) != 3:
                raise RuntimeError(f"unexpected nvidia-smi row: {line!r}")
            try:
                devices.append(Telemetry(float(fields[0]), int(fields[1]), int(fields[2])))
            except ValueError as exc:
                raise RuntimeError(f"invalid nvidia-smi telemetry row: {line!r}") from exc
        if not devices:
            raise RuntimeError("nvidia-smi returned no GPU telemetry rows")
        # A multi-GPU worker throttles conservatively using its hottest GPU and
        # lowest headroom, even when these come from different physical devices.
        hottest = max(device.temperature_c for device in devices)
        least_free = min(device.memory_free_mb for device in devices)
        selected = min(devices, key=lambda device: device.memory_free_mb)
        result = Telemetry(hottest, selected.memory_total_mb,
                           selected.memory_total_mb - least_free)
        result.validate()
        return result


@dataclass(frozen=True)
class ThermalPolicy:
    hot_c: float = 80.0
    critical_c: float = 88.0
    resume_c: float = 74.0
    low_vram_mb: int = 1024
    critical_vram_mb: int = 512
    resume_vram_mb: int = 1536
    normal_concurrency: int = 8
    throttled_concurrency: int = 3
    normal_batch_tokens: int = 512
    throttled_batch_tokens: int = 128

    def __post_init__(self):
        if not (self.resume_c < self.hot_c < self.critical_c):
            raise ValueError("require resume_c < hot_c < critical_c")
        if not (self.critical_vram_mb < self.low_vram_mb < self.resume_vram_mb):
            raise ValueError("require critical_vram_mb < low_vram_mb < resume_vram_mb")
        if min(self.throttled_concurrency, self.throttled_batch_tokens) < 1:
            raise ValueError("throttled limits must be positive")
        if self.throttled_concurrency > self.normal_concurrency:
            raise ValueError("throttled concurrency cannot exceed normal concurrency")
        if self.throttled_batch_tokens > self.normal_batch_tokens:
            raise ValueError("throttled batch cannot exceed normal batch")


class ThermalGuard:
    """Hysteretic admission controller for overnight inference workloads."""

    NORMAL = "normal"
    THROTTLED = "throttled"
    PAUSED = "paused"

    def __init__(self, policy: ThermalPolicy | None = None):
        self.policy = policy or ThermalPolicy()
        self.mode = self.NORMAL
        self.transitions = 0

    def update(self, telemetry: Telemetry) -> dict[str, Any]:
        telemetry.validate()
        p = self.policy
        old_mode = self.mode
        critical = (telemetry.temperature_c >= p.critical_c or
                    telemetry.memory_free_mb <= p.critical_vram_mb)
        constrained = (telemetry.temperature_c >= p.hot_c or
                       telemetry.memory_free_mb <= p.low_vram_mb)
        recovered = (telemetry.temperature_c <= p.resume_c and
                     telemetry.memory_free_mb >= p.resume_vram_mb)

        if critical:
            self.mode = self.PAUSED
        elif self.mode == self.PAUSED:
            if recovered:
                self.mode = self.NORMAL
            else:
                self.mode = self.PAUSED
        elif self.mode == self.THROTTLED:
            self.mode = self.NORMAL if recovered else self.THROTTLED
        else:
            self.mode = self.THROTTLED if constrained else self.NORMAL

        if self.mode != old_mode:
            self.transitions += 1
        reasons = []
        if telemetry.temperature_c >= p.hot_c:
            reasons.append("temperature")
        if telemetry.memory_free_mb <= p.low_vram_mb:
            reasons.append("vram_headroom")
        if self.mode == self.PAUSED and not reasons:
            reasons.append("waiting_for_recovery_hysteresis")

        if self.mode == self.NORMAL:
            concurrency, batch_tokens = p.normal_concurrency, p.normal_batch_tokens
        elif self.mode == self.THROTTLED:
            concurrency, batch_tokens = p.throttled_concurrency, p.throttled_batch_tokens
        else:
            concurrency, batch_tokens = 0, 0
        return {
            "mode": self.mode,
            "admit_requests": self.mode != self.PAUSED,
            "max_concurrency": concurrency,
            "max_batch_tokens": batch_tokens,
            "temperature_c": telemetry.temperature_c,
            "vram_free_mb": telemetry.memory_free_mb,
            "reasons": reasons,
            "transitioned": old_mode != self.mode,
            "transitions": self.transitions,
        }


def live_thermal_report() -> dict[str, Any]:
    telemetry = NvidiaSmiProvider().snapshot()
    action = ThermalGuard().update(telemetry)
    return {"telemetry": telemetry.__dict__ | {"memory_free_mb": telemetry.memory_free_mb},
            "action": action, "passed": True}


def test_thermal_guard_throttles_and_recovers_with_hysteresis() -> None:
    guard = ThermalGuard()
    normal = guard.update(Telemetry(65.0, 6144, 4000))
    assert normal["mode"] == "normal" and normal["max_concurrency"] == 8
    hot = guard.update(Telemetry(82.0, 6144, 4000))
    assert hot["mode"] == "throttled" and hot["max_concurrency"] == 3
    still_hot = guard.update(Telemetry(78.0, 6144, 4000))
    assert still_hot["mode"] == "throttled"
    recovered = guard.update(Telemetry(72.0, 6144, 4000))
    assert recovered["mode"] == "normal" and recovered["transitioned"]


def test_critical_temperature_or_vram_pauses_until_both_recover() -> None:
    guard = ThermalGuard()
    assert guard.update(Telemetry(90.0, 6144, 4000))["mode"] == "paused"
    hot_recovered_vram = guard.update(Telemetry(70.0, 6144, 5000))
    assert hot_recovered_vram["mode"] == "paused"
    full_recovery = guard.update(Telemetry(70.0, 6144, 4000))
    assert full_recovery["mode"] == "normal" and full_recovery["admit_requests"]

    vram_guard = ThermalGuard()
    low_vram = vram_guard.update(Telemetry(60.0, 6144, 5700))
    assert low_vram["mode"] == "paused" and not low_vram["admit_requests"]


def test_telemetry_and_policy_reject_invalid_bounds() -> None:
    for telemetry in (Telemetry(float("nan"), 1000, 10),
                      Telemetry(50.0, 1000, 1001),
                      Telemetry(50.0, 0, 0)):
        try:
            telemetry.validate()
        except ValueError:
            continue
        raise AssertionError("invalid telemetry was accepted")
    try:
        ThermalPolicy(hot_c=70, critical_c=68, resume_c=60)
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping thermal thresholds were accepted")


def test_live_nvidia_telemetry_and_guard_decision() -> None:
    try:
        report = live_thermal_report()
    except RuntimeError as exc:
        pytest.skip(f"live NVIDIA telemetry unavailable: {exc}")
    telemetry = report["telemetry"]
    assert 0 <= telemetry["temperature_c"] <= 120
    assert telemetry["memory_total_mb"] > 0
    assert 0 <= telemetry["memory_free_mb"] <= telemetry["memory_total_mb"]
    assert report["action"]["mode"] in {ThermalGuard.NORMAL, ThermalGuard.THROTTLED, ThermalGuard.PAUSED}


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result != pytest.ExitCode.OK:
        return int(result)
    report = live_thermal_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
