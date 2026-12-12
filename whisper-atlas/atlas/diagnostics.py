"""Runtime diagnostics & metrics collector (ATLAS-188).

Every value carries a provenance tag:
    MEASURED     read from the OS / driver at sample time (psutil, nvidia-smi)
    ESTIMATED    derived by arithmetic (e.g. model size from file bytes)
    UNAVAILABLE  the probe failed; no number is reported

Lifecycle events (model load/unload, session open/close, request queue,
token generation) update counters that are always counted, not sampled.

The original DiagnosticsCollector API (collect_metric / get_metrics /
clear_metrics) is preserved for existing callers.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

MEASURED = "measured"
ESTIMATED = "estimated"
UNAVAILABLE = "unavailable"

@dataclass
class Tagged:
    value: Any
    source: str  # MEASURED | ESTIMATED | UNAVAILABLE
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "source": self.source, "note": self.note}


def probe_ram() -> Tagged:
    """Process-wide RAM in bytes, measured via psutil."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return Tagged({"total": vm.total, "used": vm.used, "available": vm.available}, MEASURED,
                      "psutil.virtual_memory")
    except Exception as exc:  # noqa: BLE001
        return Tagged(None, UNAVAILABLE, f"psutil failed: {exc}")


def probe_vram(runner=None) -> Tagged:
    """Per-GPU VRAM in MiB, measured via nvidia-smi. `runner` is injectable for tests."""
    run = runner or _run_nvidia_smi
    try:
        out = run()
    except Exception as exc:  # noqa: BLE001
        return Tagged(None, UNAVAILABLE, f"nvidia-smi failed: {exc}")
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx, name, total, used = parts
        gpus.append({"index": int(idx), "name": name,
                     "total_mib": int(total), "used_mib": int(used)})
    if not gpus:
        return Tagged(None, UNAVAILABLE, "nvidia-smi returned no GPUs")
    return Tagged(gpus, MEASURED, "nvidia-smi --query-gpu")


def _run_nvidia_smi() -> str:
    exe = shutil.which("nvidia-smi")
    if not exe:
        raise FileNotFoundError("nvidia-smi not on PATH")
    return subprocess.check_output(
        [exe, "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        timeout=10,
    ).decode()


@dataclass
class _Model:
    path: str
    est_bytes: int
    sessions: int = 0


class DiagnosticsCollector:
    """Generic metric store plus lifecycle-driven runtime counters."""

    def __init__(self) -> None:
        self.metrics: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._models: dict[str, _Model] = {}
        self._active_sessions: set[str] = set()
        self._queued: int = 0
        self._tokens_generated: int = 0

    # --- original API (unchanged behaviour) ---
    def collect_metric(self, name, value):
        self.metrics[name] = value

    def get_metrics(self):
        return self.metrics

    def clear_metrics(self):
        self.metrics.clear()

    # --- lifecycle events ---
    def on_model_loaded(self, model_id: str, path: str | Path) -> None:
        with self._lock:
            size = Path(path).stat().st_size if Path(path).exists() else 0
            self._models[model_id] = _Model(path=str(path), est_bytes=size)

    def on_model_unloaded(self, model_id: str) -> None:
        with self._lock:
            self._models.pop(model_id, None)

    def on_session_opened(self, session_id: str, model_id: str) -> None:
        with self._lock:
            self._active_sessions.add(session_id)
            if model_id in self._models:
                self._models[model_id].sessions += 1

    def on_session_closed(self, session_id: str, model_id: str) -> None:
        with self._lock:
            self._active_sessions.discard(session_id)
            if model_id in self._models and self._models[model_id].sessions > 0:
                self._models[model_id].sessions -= 1

    def on_request_queued(self) -> None:
        with self._lock:
            self._queued += 1

    def on_request_dequeued(self) -> None:
        with self._lock:
            self._queued = max(0, self._queued - 1)

    def on_tokens_generated(self, n: int) -> None:
        if n < 0:
            raise ValueError("token count must be non-negative")
        with self._lock:
            self._tokens_generated += n

    # --- snapshot ---
    def snapshot(self, ram_probe=probe_ram, vram_probe=probe_vram) -> dict[str, Any]:
        """Return a full view. Counters are exact; RAM/VRAM are measured at call time;
        model memory is an ESTIMATE (file size), never presented as measured."""
        with self._lock:
            models = {
                mid: {
                    "path": m.path,
                    "active_sessions": m.sessions,
                    "resident_bytes_estimate": Tagged(m.est_bytes, ESTIMATED,
                                                        "model file size; not a live allocation").to_dict(),
                }
                for mid, m in self._models.items()
            }
            counters = {
                "loaded_models": Tagged(len(self._models), MEASURED, "lifecycle counter").to_dict(),
                "active_sessions": Tagged(len(self._active_sessions), MEASURED, "lifecycle counter").to_dict(),
                "queued_requests": Tagged(self._queued, MEASURED, "lifecycle counter").to_dict(),
                "tokens_generated": Tagged(self._tokens_generated, MEASURED, "lifecycle counter").to_dict(),
            }
        return {
            "models": models,
            "counters": counters,
            "ram": ram_probe().to_dict(),
            "vram": vram_probe().to_dict(),
        }

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.snapshot(**kwargs), indent=2, sort_keys=True)