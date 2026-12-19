"""Adaptive speculative draft-length tuning from measured acceptance data."""
from __future__ import annotations

import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.perf.speculative_ctrl import SpeculativeController  # noqa: E402

PASS_TOKEN = "ATLAS3_134_R2_SPEC_TUNER_OK"


@dataclass(frozen=True)
class TunerConfig:
    min_k: int = 1
    max_k: int = 8
    initial_k: int = 4
    window_rounds: int = 12
    min_observations: int = 4
    increase_rate: float = 0.82
    decrease_rate: float = 0.55

    def validate(self) -> None:
        if not (1 <= self.min_k <= self.initial_k <= self.max_k <= 32):
            raise ValueError("require 1 <= min_k <= initial_k <= max_k <= 32")
        if self.window_rounds < 1 or not 1 <= self.min_observations <= self.window_rounds:
            raise ValueError("min_observations must fit inside a positive rolling window")
        if not (0 <= self.decrease_rate < self.increase_rate <= 1):
            raise ValueError("require 0 <= decrease_rate < increase_rate <= 1")


class DraftLengthTuner:
    """Bounded rolling-rate controller suitable for a SpeculativeController.

    A draft grows only after a minimum sample count and a high acceptance rate;
    a low rate shrinks it. The dead band between thresholds prevents oscillation.
    """

    def __init__(self, config: TunerConfig | None = None):
        self.config = config or TunerConfig()
        self.config.validate()
        self.k = self.config.initial_k
        self._samples: deque[tuple[int, int]] = deque(maxlen=self.config.window_rounds)
        self._lock = RLock()
        self._last_cumulative: tuple[int, int] | None = None
        self._adjustments = 0
        self._rounds_seen = 0

    def observe_round(self, proposed: int, accepted: int) -> dict[str, Any]:
        if isinstance(proposed, bool) or isinstance(accepted, bool):
            raise ValueError("proposed and accepted must be integer counts")
        if not isinstance(proposed, int) or not isinstance(accepted, int):
            raise ValueError("proposed and accepted must be integer counts")
        if proposed < 0 or accepted < 0 or accepted > proposed:
            raise ValueError("require 0 <= accepted <= proposed")
        with self._lock:
            old_k = self.k
            self._samples.append((accepted, proposed))
            self._rounds_seen += 1
            total_accepted = sum(item[0] for item in self._samples)
            total_proposed = sum(item[1] for item in self._samples)
            rate = total_accepted / total_proposed if total_proposed else 1.0
            count = sum(1 for _, count in self._samples if count > 0)

            if count >= self.config.min_observations:
                if rate >= self.config.increase_rate:
                    self.k = min(self.config.max_k, self.k + 1)
                elif rate <= self.config.decrease_rate:
                    self.k = max(self.config.min_k, self.k - 1)
            if self.k != old_k:
                self._adjustments += 1
            return self.snapshot(rate=rate, observations=count, total_proposed=total_proposed,
                                 total_accepted=total_accepted, previous_k=old_k)

    def observe_cumulative(self, proposed: int, accepted: int) -> dict[str, Any]:
        """Consume monotonically increasing stats from SpeculativeController.stats."""
        if proposed < 0 or accepted < 0 or accepted > proposed:
            raise ValueError("require 0 <= accepted <= proposed")
        with self._lock:
            previous = self._last_cumulative
            if previous is None:
                delta_proposed, delta_accepted = proposed, accepted
            else:
                delta_proposed, delta_accepted = proposed - previous[0], accepted - previous[1]
                if delta_proposed < 0 or delta_accepted < 0:
                    raise ValueError("cumulative speculative counters cannot move backwards")
                if delta_accepted > delta_proposed:
                    raise ValueError("cumulative accepted delta cannot exceed proposed delta")
            self._last_cumulative = (proposed, accepted)
            # Avoid holding the reentrant lock while delegating is safe because
            # RLock keeps the update atomic for other tuner callers.
            return self.observe_round(delta_proposed, delta_accepted)

    def apply(self, controller: Any) -> int:
        """Set the controller's live K value and return the applied draft length."""
        with self._lock:
            if not hasattr(controller, "k"):
                raise TypeError("controller must expose a mutable k attribute")
            if not hasattr(controller, "k_min") or not hasattr(controller, "k_max"):
                raise TypeError("controller must expose k_min and k_max bounds")
            low = max(self.config.min_k, int(controller.k_min))
            high = min(self.config.max_k, int(controller.k_max))
            if low > high:
                raise ValueError("controller and tuner draft bounds do not overlap")
            controller.k = min(high, max(low, self.k))
            return controller.k

    def snapshot(self, **overrides) -> dict[str, Any]:
        with self._lock:
            accepted = sum(item[0] for item in self._samples)
            proposed = sum(item[1] for item in self._samples)
            report = {
                "k": self.k,
                "min_k": self.config.min_k,
                "max_k": self.config.max_k,
                "rolling_acceptance_rate": accepted / proposed if proposed else None,
                "rounds_seen": self._rounds_seen,
                "window_rounds": len(self._samples),
                "adjustments": self._adjustments,
            }
            report.update(overrides)
            return report


def _run_controller_probe() -> dict[str, Any]:
    distribution = lambda _tokens: (0.0, 1.0, 0.0, 0.0)
    controller = SpeculativeController(
        draft_fn=distribution,
        target_fn=distribution,
        k_min=1,
        k_max=8,
        seed=134,
        greedy=True,
    )
    tuner = DraftLengthTuner(TunerConfig(min_k=1, max_k=8, initial_k=2,
                                         window_rounds=8, min_observations=2,
                                         increase_rate=0.75, decrease_rate=0.4))
    observations = []
    for _ in range(4):
        controller.generate((0, 1), max_new_tokens=6)
        stats = controller.stats
        observations.append(tuner.observe_cumulative(stats.proposed, stats.accepted))
        tuner.apply(controller)
    return {"controller": controller.stats.to_dict(), "tuner": tuner.snapshot(),
            "applied_k": controller.k, "observations": observations}


def test_high_acceptance_grows_and_low_acceptance_shrinks_within_bounds() -> None:
    tuner = DraftLengthTuner(TunerConfig(initial_k=3, window_rounds=4,
                                         min_observations=2, increase_rate=0.8,
                                         decrease_rate=0.4))
    for _ in range(4):
        report = tuner.observe_round(4, 4)
    assert report["k"] == 6
    for _ in range(8):
        report = tuner.observe_round(4, 0)
    assert report["k"] == tuner.config.min_k
    assert tuner.observe_round(4, 4)["k"] >= tuner.config.min_k


def test_deadband_zero_work_and_invalid_counts_are_safe() -> None:
    tuner = DraftLengthTuner(TunerConfig(initial_k=4, min_observations=2,
                                         window_rounds=4, increase_rate=0.8,
                                         decrease_rate=0.3))
    for _ in range(3):
        report = tuner.observe_round(10, 5)
    assert report["k"] == 4
    empty = tuner.observe_round(0, 0)
    assert empty["k"] == 4
    for proposed, accepted in ((-1, 0), (2, 3), (1.5, 1), (True, False)):
        try:
            tuner.observe_round(proposed, accepted)
        except ValueError:
            continue
        raise AssertionError(f"invalid acceptance counts accepted: {(proposed, accepted)}")


def test_cumulative_controller_stats_and_live_k_application() -> None:
    report = _run_controller_probe()
    assert report["controller"]["proposed"] > 0
    assert report["controller"]["accepted"] == report["controller"]["proposed"]
    assert report["tuner"]["k"] > 2
    assert report["applied_k"] == report["tuner"]["k"]
    tuner = DraftLengthTuner()
    tuner.observe_cumulative(10, 8)
    try:
        tuner.observe_cumulative(9, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("backwards cumulative counters were accepted")
    assert tuner.observe_cumulative(11, 9)["rolling_acceptance_rate"] > 0


def test_bounds_and_configuration_are_validated() -> None:
    for config in (TunerConfig(min_k=0), TunerConfig(min_k=5, initial_k=4),
                   TunerConfig(window_rounds=2, min_observations=3),
                   TunerConfig(increase_rate=0.4, decrease_rate=0.5)):
        try:
            DraftLengthTuner(config)
        except ValueError:
            continue
        raise AssertionError(f"invalid tuner config accepted: {config}")


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result != pytest.ExitCode.OK:
        return int(result)
    report = _run_controller_probe()
    print(json.dumps(report, indent=2, sort_keys=True))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
