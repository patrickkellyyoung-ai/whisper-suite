"""Measure validated workgroup and subgroup variants on a live wgpu device."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from statistics import median
from string import Template
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import wgpu

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.wgpu_driver import WgpuComputeDriver

LOGGER = logging.getLogger(__name__)


class TuningError(RuntimeError):
    """No valid candidate, or a candidate produced incorrect arithmetic."""


@dataclass(frozen=True)
class Trial:
    variant: str
    workgroup_size: int
    milliseconds: tuple[float, ...]

    @property
    def median_ms(self) -> float:
        return median(self.milliseconds)


@dataclass(frozen=True)
class TuningReport:
    best: Trial
    trials: tuple[Trial, ...]
    rejected: tuple[str, ...]
    measurement: str = "host dispatch plus synchronized readback; not GPU timestamp-query timing"


def tune_workgroups(
    driver: WgpuComputeDriver, templates: Mapping[str, str], bindings: Sequence[Any],
    element_count: int, expected: np.ndarray, *, candidates: Sequence[int] = (32, 64, 128, 256),
    repeats: int = 5, warmups: int = 1, rtol: float = 1e-5, atol: float = 1e-6,
) -> TuningReport:
    """Templates use $WORKGROUP_SIZE; output is the last binding and must match expected."""
    for name, value, minimum in (("element_count", element_count, 1), ("repeats", repeats, 1),
                                 ("warmups", warmups, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not bindings or not templates or set(templates) - {"plain", "subgroup"}:
        raise ValueError("provide bindings and plain and/or subgroup shader templates")
    sizes = tuple(candidates)
    if not sizes or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in sizes):
        raise ValueError("workgroup candidates must be positive integers")
    sizes = tuple(dict.fromkeys(sizes))
    if not all(math.isfinite(value) and value >= 0 for value in (rtol, atol)):
        raise ValueError("comparison tolerances must be finite and nonnegative")
    expected = np.asarray(expected)
    if not expected.size:
        raise ValueError("expected output must not be empty")
    trials = []
    rejected = []
    limits = driver.device.limits
    maximum = min(limits["max-compute-workgroup-size-x"], limits["max-compute-invocations-per-workgroup"])
    for variant, source in templates.items():
        template = Template(source)
        matches = list(template.pattern.finditer(source))
        identifiers = {m.group("named") or m.group("braced") for m in matches
                       if m.group("named") or m.group("braced")}
        if identifiers != {"WORKGROUP_SIZE"} or any(m.group("invalid") is not None for m in matches):
            raise ValueError("shader templates must use only the WORKGROUP_SIZE placeholder")
        if variant == "subgroup" and "subgroup" not in driver.device.features:
            rejected.append("subgroup: feature not enabled on the selected device")
            continue
        for size in sizes:
            groups = (element_count + size - 1) // size
            if size > maximum or groups > limits["max-compute-workgroups-per-dimension"]:
                rejected.append(f"{variant}/{size}: exceeds device compute limits")
                continue
            try:
                pipeline = driver.compile_compute(template.substitute(WORKGROUP_SIZE=size))
            except (wgpu.GPUError, RuntimeError) as exc:
                reason = f"{variant}/{size}: native compilation failed: {exc}"
                LOGGER.warning("%s", reason)
                rejected.append(reason)
                continue
            samples = []
            for run in range(warmups + repeats):
                start = time.perf_counter()
                driver.dispatch(pipeline, bindings, (groups, 1, 1))
                actual = driver.read_buffer(bindings[-1], expected.dtype, expected.shape)
                elapsed = (time.perf_counter() - start) * 1000
                try:
                    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)
                except AssertionError as exc:
                    LOGGER.exception("Incorrect tuning candidate %s/%s", variant, size)
                    raise TuningError(f"incorrect output from {variant}/{size}: {exc}") from exc
                if run >= warmups:
                    samples.append(elapsed)
            trials.append(Trial(variant, size, tuple(samples)))
    if not trials:
        raise TuningError("no usable workgroup candidates: " + "; ".join(rejected))
    for reason in rejected:
        LOGGER.info("Tuning candidate rejected: %s", reason)
    best = min(trials, key=lambda trial: (trial.median_ms, trial.variant, trial.workgroup_size))
    return TuningReport(best, tuple(trials), tuple(rejected))


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_155_workgroup_tuner.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_155_WORKGROUP_TUNER_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
