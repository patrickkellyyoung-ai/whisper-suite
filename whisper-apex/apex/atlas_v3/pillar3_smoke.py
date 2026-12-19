"""Pillar 3 integration smoke: hot-swap + live streaming + metrics (APEX2-090-R2).

Runs one Studio turn through the Pillar 3 stack:

  * FallbackRouter performs the hot-swap: if the ATLAS tier hangs or errors, the
    request moves to Ollama without restarting anything.
  * The reply is streamed word-by-word into TokenRateSeries (live token rate).
  * render: the rate series is drawn as a sparkline and the VRAM/temperature
    gauge line is produced from nvidia-smi output (injected, so the smoke is
    deterministic on any machine).

``run_turn`` returns a metrics report; ``main`` checks it end to end.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import fallback_router as fr  # noqa: E402
from apex.atlas_v3.toks_sparkline import TokenRateSeries, sparkline  # noqa: E402
from apex.atlas_v3.ui_vram_bar import bar_text  # noqa: E402

NVSMI_SAMPLE = "0, NVIDIA GeForce RTX 3050, 6144, 8192, 66, 91\n"


class FakeClock:
    def __init__(self, start: float = 0.0, step: float = 0.25) -> None:
        self.now = start
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


def _stream(text: str, clock: FakeClock, series: TokenRateSeries) -> List[str]:
    """Emit words one at a time, recording each into the rate series at clock time."""
    words = text.split()
    for word in words:
        series.record(1, at=clock())
    return words


def run_turn(
    prompt: str,
    atlas: Callable[[str], str],
    ollama: Callable[[str], str],
    clock: Optional[FakeClock] = None,
    nvsmi_runner: Optional[Callable[[List[str]], str]] = None,
) -> Dict[str, object]:
    clock = clock or FakeClock()
    router = fr.FallbackRouter(
        backends={fr.TIER_ATLAS: atlas, fr.TIER_OLLAMA: ollama, fr.TIER_CLOUD: lambda p: ""},
        timeouts={fr.TIER_ATLAS: 0.2, fr.TIER_OLLAMA: 2.0, fr.TIER_CLOUD: 2.0},
        cloud_enabled=False,
    )
    try:
        try:
            result = router.route(prompt)
        except fr.RouterError as exc:
            return {
                "served_by": None,
                "error": exc.code,
                "attempts": [(a.tier, a.outcome) for a in exc.attempts],
                "tokens": 0,
                "sparkline": "",
                "gpu_bar": bar_text(nvsmi_runner or (lambda argv: NVSMI_SAMPLE)),
            }
    finally:
        router.close()

    series = TokenRateSeries(window_s=8, bucket_s=1, clock=lambda: clock.now)
    words = _stream(str(result.value), clock, series)
    rates = series.rates(now=clock.now)
    return {
        "served_by": result.tier,
        "error": None,
        "attempts": [(a.tier, a.outcome) for a in result.attempts],
        "tokens": series.total_tokens,
        "words": len(words),
        "sparkline": sparkline(rates),
        "gpu_bar": bar_text(nvsmi_runner or (lambda argv: NVSMI_SAMPLE)),
    }


def run_smoke() -> Dict[str, Dict[str, object]]:
    slow_release = threading.Event()

    def hung_atlas(prompt: str) -> str:
        slow_release.wait(1.0)
        return "atlas answered"

    def ollama(prompt: str) -> str:
        return f"local reply to {prompt} with several streamed words"

    report = {
        "hot_swap": run_turn("hello", hung_atlas, ollama),
        "healthy": run_turn("hello", lambda p: "fast atlas reply here", ollama),
    }
    slow_release.set()

    def broken(prompt: str) -> str:
        raise RuntimeError("device lost")

    report["total_outage"] = run_turn("hello", broken, broken)
    return report


def main() -> int:
    r = run_smoke()
    swap = r["hot_swap"]
    assert swap["served_by"] == fr.TIER_OLLAMA, swap
    assert swap["attempts"][0] == (fr.TIER_ATLAS, fr.OUTCOME_TIMEOUT), swap["attempts"]
    assert swap["tokens"] == swap["words"] > 0
    assert swap["gpu_bar"] == "GPU0 VRAM 75% 66C", swap["gpu_bar"]
    healthy = r["healthy"]
    assert healthy["served_by"] == fr.TIER_ATLAS and len(healthy["attempts"]) == 1
    outage = r["total_outage"]
    assert outage["error"] == fr.ERR_ALL_FAILED and outage["served_by"] is None
    assert outage["sparkline"] == ""
    print("pillar3 smoke self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
