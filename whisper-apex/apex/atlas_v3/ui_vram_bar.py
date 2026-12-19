"""Live VRAM & GPU temperature gauge for the APEX top bar (APEX2-068-R2).

Pipeline:
  1. ``query_nvidia_smi`` runs ``nvidia-smi`` with CSV output (injectable runner).
  2. ``parse_nvidia_smi_csv`` turns that CSV into ``GpuStat`` records. ``[N/A]``
     or ``[Not Supported]`` fields become ``None`` instead of fake zeros.
  3. ``gauge_for`` derives a ``GaugeState``: VRAM fraction and band, and a
     temperature band, using fixed thresholds.
  4. ``render_top_bar`` produces the one-line text the top bar shows.

Bands:
  VRAM  ok < 75% <= warn < 90% <= critical
  Temp  ok < 70C <= warm < 85C <= hot
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

VRAM_WARN = 0.75
VRAM_CRIT = 0.90
TEMP_WARM = 70
TEMP_HOT = 85

NVIDIA_SMI_QUERY = "index,name,memory.used,memory.total,temperature.gpu,utilization.gpu"
_UNAVAILABLE = {"[N/A]", "[Not Supported]", "N/A", ""}


class GaugeError(Exception):
    """Raised when nvidia-smi is missing, fails, or prints an unexpected layout."""


@dataclass(frozen=True)
class GpuStat:
    index: int
    name: str
    mem_used_mib: Optional[float]
    mem_total_mib: Optional[float]
    temp_c: Optional[int]
    util_pct: Optional[int]


@dataclass(frozen=True)
class GaugeState:
    gpu_index: int
    name: str
    vram_fraction: Optional[float]
    vram_band: str   # ok | warn | critical | unknown
    temp_c: Optional[int]
    temp_band: str   # ok | warm | hot | unknown


def _num(raw: str, cast):
    text = raw.strip()
    if text in _UNAVAILABLE:
        return None
    try:
        return cast(float(text)) if cast is int else float(text)
    except ValueError as exc:
        raise GaugeError(f"unexpected numeric field: {raw!r}") from exc


def parse_nvidia_smi_csv(text: str) -> List[GpuStat]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output."""
    stats: List[GpuStat] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            raise GaugeError(f"expected 6 fields, got {len(parts)}: {line!r}")
        idx = _num(parts[0], int)
        if idx is None:
            raise GaugeError(f"GPU index missing: {line!r}")
        stats.append(GpuStat(
            index=idx,
            name=parts[1],
            mem_used_mib=_num(parts[2], float),
            mem_total_mib=_num(parts[3], float),
            temp_c=_num(parts[4], int),
            util_pct=_num(parts[5], int),
        ))
    return stats


def gauge_for(stat: GpuStat) -> GaugeState:
    frac: Optional[float] = None
    if stat.mem_used_mib is not None and stat.mem_total_mib and stat.mem_total_mib > 0:
        frac = max(0.0, min(1.0, stat.mem_used_mib / stat.mem_total_mib))
    if frac is None:
        vram_band = "unknown"
    elif frac >= VRAM_CRIT:
        vram_band = "critical"
    elif frac >= VRAM_WARN:
        vram_band = "warn"
    else:
        vram_band = "ok"

    if stat.temp_c is None:
        temp_band = "unknown"
    elif stat.temp_c >= TEMP_HOT:
        temp_band = "hot"
    elif stat.temp_c >= TEMP_WARM:
        temp_band = "warm"
    else:
        temp_band = "ok"

    return GaugeState(
        gpu_index=stat.index, name=stat.name, vram_fraction=frac,
        vram_band=vram_band, temp_c=stat.temp_c, temp_band=temp_band,
    )


def render_top_bar(states: Sequence[GaugeState]) -> str:
    if not states:
        return "GPU: none detected"
    parts = []
    for s in states:
        if s.vram_fraction is None:
            vram = "VRAM ?"
        else:
            vram = f"VRAM {s.vram_fraction * 100:.0f}%"
        temp = "--C" if s.temp_c is None else f"{s.temp_c}C"
        flag = " !" if s.vram_band == "critical" or s.temp_band == "hot" else ""
        parts.append(f"GPU{s.gpu_index} {vram} {temp}{flag}")
    return " | ".join(parts)


Runner = Callable[[List[str]], str]


def _default_runner(argv: List[str]) -> str:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except FileNotFoundError as exc:
        raise GaugeError("nvidia-smi is not installed or not on PATH") from exc
    if proc.returncode != 0:
        raise GaugeError(f"nvidia-smi failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def query_nvidia_smi(runner: Optional[Runner] = None) -> List[GpuStat]:
    argv = ["nvidia-smi", f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"]
    return parse_nvidia_smi_csv((runner or _default_runner)(argv))


def bar_text(runner: Optional[Runner] = None) -> str:
    try:
        return render_top_bar([gauge_for(s) for s in query_nvidia_smi(runner)])
    except GaugeError as exc:
        return f"GPU: unavailable ({exc})"


def main() -> int:
    sample = "0, NVIDIA GeForce RTX 3050, 7000, 8192, 61, 12"
    states = [gauge_for(s) for s in parse_nvidia_smi_csv(sample)]
    assert render_top_bar(states) == "GPU0 VRAM 85% 61C", render_top_bar(states)
    print("ui_vram_bar self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
