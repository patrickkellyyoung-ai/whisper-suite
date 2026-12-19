"""WHISP-389: AI benchmark advisor (`whisper bench --advise`)."""

from __future__ import annotations

from typing import Dict, List


def advise_benchmarks(metrics: Dict[str, float]) -> List[str]:
    advice: List[str] = []
    if metrics.get("allocations_per_call", 0.0) > 10.0:
        advice.append("Reduce heap allocations inside hot loops; reuse buffers or preallocate capacity.")
    if metrics.get("vm_time_ms", 0.0) > 50.0 and metrics.get("native_time_ms", 0.0) < metrics.get("vm_time_ms", 0.0) * 0.25:
        advice.append("Use `whisper build` or `--fast` (whisper_core) for CPU-bound loops.")
    if metrics.get("cache_hit_rate", 1.0) < 0.5:
        advice.append("Consider adding `@cache` to pure recursive or repeated functions.")
    if not advice:
        advice.append("Performance profile looks balanced; no immediate bottlenecks detected.")
    return advice
