"""NaN/Inf activation guard & numerical stability telemetry (ATLAS3-073).

Pillar 2 of Whisper ATLAS v3.0 Zero-Wrapper: GPU-resident transformer forward.

Native quantized kernels can emit NaN or Inf activations when a scale factor
underflows, a RoPE angle explodes, or an attention softmax overflows. This
module is the CPU-side reference guard and telemetry sink used around each
forward layer:

  * :func:`tensor_stats` computes NaN/Inf counts, min/max/mean, std, abs-max,
    L2 norm and health flags for arbitrarily nested activation tensors.
  * :func:`stability_guard` applies a policy: ``raise`` (fail fast with the
    exact index of the offending value), ``sanitize`` (replace NaN/Inf with
    0.0), or ``clamp`` (replace non-finite values with clamped bounds and
    saturate finite outliers beyond ``clamp_abs``).
  * :class:`StabilityTelemetry` records per-call stats, replaced counts and
    first failures; :class:`ActivationGuard` combines policy + telemetry for
    layer-by-layer checks.

Pure Python; also accepts NumPy arrays via ``tolist()``. Passing self-test
prints ATLAS3_073_OK.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PASS_TOKEN = "ATLAS3_073_OK"

MODE_RAISE = "raise"
MODE_SANITIZE = "sanitize"
MODE_CLAMP = "clamp"
VALID_MODES = (MODE_RAISE, MODE_SANITIZE, MODE_CLAMP)
DEFAULT_CLAMP_ABS = 65504.0  # FP16 max finite magnitude
OVERFLOW_RISK_ABS = 1.0e4
UNDERFLOW_RISK_ABS = 1.0e-7


class GuardError(ValueError):
    """Raised for invalid guard policy or non-numeric tensor content."""


class NumericalInstabilityError(RuntimeError):
    """Raised in raise mode when an activation contains NaN or Inf."""

    def __init__(self, name: str, stats: "TensorStats",
                 first_index: Optional[Tuple[int, ...]]):
        self.name = name
        self.stats = stats
        self.first_index = first_index
        where = "flat" if not first_index else "index " + "".join(
            f"[{i}]" for i in first_index)
        super().__init__(
            f"non-finite activation in '{name}' ({where}): "
            f"{stats.n_nan} NaN, {stats.n_inf} Inf of {stats.count} values")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "first_index": list(self.first_index) if self.first_index else [],
            "stats": self.stats.as_dict(),
        }


@dataclass(frozen=True)
class GuardPolicy:
    mode: str = MODE_RAISE
    clamp_abs: float = DEFAULT_CLAMP_ABS

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise GuardError(f"mode must be one of {VALID_MODES}, got {self.mode!r}")
        if not math.isfinite(self.clamp_abs) or self.clamp_abs <= 0:
            raise GuardError(f"clamp_abs must be positive and finite, got {self.clamp_abs!r}")


@dataclass(frozen=True)
class TensorStats:
    name: str
    count: int
    n_nan: int
    n_inf: int
    n_zero: int
    n_finite: int
    minimum: float
    maximum: float
    mean: float
    std: float
    abs_max: float
    l2_norm: float

    @property
    def finite(self) -> bool:
        return self.n_nan == 0 and self.n_inf == 0

    @property
    def flags(self) -> List[str]:
        out: List[str] = []
        if self.count == 0:
            out.append("empty")
        if self.n_nan:
            out.append("nan")
        if self.n_inf:
            out.append("inf")
        if self.count > 0 and self.n_finite == 0 and self.n_nan == 0 and self.n_inf == 0:
            out.append("no_finite")
        if self.count > 0 and self.n_finite == self.count and self.abs_max == 0.0:
            out.append("all_zero")
        if self.abs_max >= OVERFLOW_RISK_ABS:
            out.append("overflow_risk")
        if 0.0 < self.abs_max <= UNDERFLOW_RISK_ABS:
            out.append("underflow_risk")
        return out

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "n_nan": self.n_nan,
            "n_inf": self.n_inf,
            "n_zero": self.n_zero,
            "n_finite": self.n_finite,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.mean,
            "std": self.std,
            "abs_max": self.abs_max,
            "l2_norm": self.l2_norm,
            "finite": self.finite,
            "flags": self.flags,
        }


@dataclass(frozen=True)
class GuardResult:
    name: str
    values: Any
    stats: TensorStats
    output_stats: TensorStats
    triggered: bool
    action: str
    replaced_nonfinite: int = 0
    clamped: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "triggered": self.triggered,
            "action": self.action,
            "replaced_nonfinite": self.replaced_nonfinite,
            "clamped": self.clamped,
            "stats": self.stats.as_dict(),
            "output_stats": self.output_stats.as_dict(),
        }


def _normalise_root(values: Any) -> Any:
    if isinstance(values, (list, tuple)):
        return values
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return [values]
    if hasattr(values, "tolist"):
        return values.tolist()
    if isinstance(values, Iterable) and not isinstance(values, (str, bytes, Mapping)):
        return list(values)
    raise GuardError(f"unsupported activation container: {type(values).__name__}")


def _iter_leaves(values: Any, path: Tuple[int, ...] = ()):
    if isinstance(values, (list, tuple)):
        for idx, item in enumerate(values):
            yield from _iter_leaves(item, path + (idx,))
    elif isinstance(values, (int, float)) and not isinstance(values, bool):
        yield path, float(values)
    else:
        raise GuardError(
            f"non-numeric activation value {values!r} at index {path}")


def _map_leaves(values: Any, transform) -> Any:
    if isinstance(values, (list, tuple)):
        return [_map_leaves(item, transform) for item in values]
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return transform(float(values))
    raise GuardError(f"non-numeric activation value {values!r}")


def first_nonfinite_index(values: Any) -> Optional[Tuple[int, ...]]:
    root = _normalise_root(values)
    for path, val in _iter_leaves(root):
        if not math.isfinite(val):
            return path
    return None


def tensor_stats(values: Any, name: str = "tensor") -> TensorStats:
    """Compute numerical statistics for a (possibly nested) activation tensor."""
    root = _normalise_root(values)
    count = 0
    n_nan = 0
    n_inf = 0
    n_zero = 0
    n_finite = 0
    finite_sum = 0.0
    finite_sq = 0.0
    lo = math.inf
    hi = -math.inf
    abs_max = 0.0
    for _path, val in _iter_leaves(root):
        count += 1
        if math.isnan(val):
            n_nan += 1
            continue
        if math.isinf(val):
            n_inf += 1
            continue
        n_finite += 1
        finite_sum += val
        finite_sq += val * val
        if val == 0.0:
            n_zero += 1
        if val < lo:
            lo = val
        if val > hi:
            hi = val
        av = abs(val)
        if av > abs_max:
            abs_max = av
    mean = finite_sum / n_finite if n_finite else 0.0
    variance = max(0.0, finite_sq / n_finite - mean * mean) if n_finite else 0.0
    std = math.sqrt(variance)
    l2 = math.sqrt(finite_sq)
    if n_finite == 0:
        lo = hi = 0.0
    return TensorStats(
        name=name, count=count, n_nan=n_nan, n_inf=n_inf, n_zero=n_zero,
        n_finite=n_finite, minimum=lo, maximum=hi, mean=mean, std=std,
        abs_max=abs_max, l2_norm=l2,
    )


def stability_guard(values: Any, name: str = "activation",
                    policy: Optional[GuardPolicy] = None) -> GuardResult:
    """Check (and optionally repair) a tensor according to ``policy``."""
    if not isinstance(name, str) or not name:
        raise GuardError("activation name must be a non-empty string")
    pol = policy or GuardPolicy()
    pol.validate()
    root = _normalise_root(values)
    stats = tensor_stats(root, name=name)
    triggered = not stats.finite
    if triggered and pol.mode == MODE_RAISE:
        raise NumericalInstabilityError(name, stats, first_nonfinite_index(root))
    if not triggered and pol.mode != MODE_CLAMP:
        return GuardResult(name=name, values=root, stats=stats, output_stats=stats,
                           triggered=False, action="none")

    replaced = 0
    clamped = 0

    def clean(val: float) -> float:
        nonlocal replaced, clamped
        if math.isnan(val):
            replaced += 1
            return 0.0
        if math.isinf(val):
            replaced += 1
            if pol.mode == MODE_SANITIZE:
                return 0.0
            return pol.clamp_abs if val > 0 else -pol.clamp_abs
        if pol.mode == MODE_CLAMP and abs(val) > pol.clamp_abs:
            clamped += 1
            return pol.clamp_abs if val > 0 else -pol.clamp_abs
        return val

    cleaned = _map_leaves(root, clean)
    out_stats = tensor_stats(cleaned, name=name)
    if pol.mode == MODE_SANITIZE:
        action = "sanitize" if replaced else "none"
    elif pol.mode == MODE_CLAMP:
        action = "clamp" if (replaced or clamped) else "none"
    else:
        action = "none"
    return GuardResult(
        name=name, values=cleaned, stats=stats, output_stats=out_stats,
        triggered=triggered or clamped > 0 or replaced > 0,
        action=action, replaced_nonfinite=replaced, clamped=clamped,
    )


class StabilityTelemetry:
    """Bounded history of activation checks with aggregate health summary."""

    def __init__(self, max_history: int = 1000):
        if not isinstance(max_history, int) or max_history <= 0:
            raise GuardError("max_history must be positive")
        self.max_history = max_history
        self._events: List[Dict[str, Any]] = []
        self._total_calls = 0
        self._nonfinite_events = 0
        self._total_nonfinite = 0
        self._total_replaced = 0
        self._total_clamped = 0
        self._max_abs_seen = 0.0
        self._first_failure: Optional[Dict[str, Any]] = None
        self._layers_affected: Dict[str, int] = {}

    def record(self, result: GuardResult) -> None:
        self._total_calls += 1
        nonfinite = result.stats.n_nan + result.stats.n_inf
        self._total_nonfinite += nonfinite
        self._total_replaced += result.replaced_nonfinite
        self._total_clamped += result.clamped
        if math.isfinite(result.stats.abs_max):
            self._max_abs_seen = max(self._max_abs_seen, result.stats.abs_max)
        event = {
            "name": result.name,
            "n_nan": result.stats.n_nan,
            "n_inf": result.stats.n_inf,
            "triggered": result.triggered,
            "action": result.action,
            "replaced": result.replaced_nonfinite,
            "clamped": result.clamped,
            "finite_after": result.output_stats.finite,
            "abs_max": result.stats.abs_max,
            "flags": result.stats.flags,
        }
        self._events.append(event)
        if len(self._events) > self.max_history:
            self._events.pop(0)
        if result.triggered or nonfinite:
            self._nonfinite_events += 1
            self._layers_affected[result.name] = self._layers_affected.get(result.name, 0) + 1
            if self._first_failure is None and nonfinite:
                self._first_failure = {
                    "name": result.name,
                    "n_nan": result.stats.n_nan,
                    "n_inf": result.stats.n_inf,
                    "action": result.action,
                }

    def reset(self) -> None:
        self._events.clear()
        self._total_calls = 0
        self._nonfinite_events = 0
        self._total_nonfinite = 0
        self._total_replaced = 0
        self._total_clamped = 0
        self._max_abs_seen = 0.0
        self._first_failure = None
        self._layers_affected = {}

    @property
    def healthy(self) -> bool:
        return self._total_nonfinite == 0

    def history(self) -> List[Dict[str, Any]]:
        return [dict(e) for e in self._events]

    def summary(self) -> Dict[str, Any]:
        worst_layer = None
        if self._layers_affected:
            worst_layer = max(self._layers_affected.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return {
            "total_calls": self._total_calls,
            "nonfinite_events": self._nonfinite_events,
            "total_nonfinite": self._total_nonfinite,
            "total_replaced": self._total_replaced,
            "total_clamped": self._total_clamped,
            "max_abs_seen": self._max_abs_seen,
            "layers_affected": dict(self._layers_affected),
            "worst_layer": worst_layer,
            "first_failure": dict(self._first_failure) if self._first_failure else None,
            "healthy": self.healthy,
            "recorded_events": len(self._events),
        }


class ActivationGuard:
    """Policy + telemetry bundle for checking activations layer by layer."""

    def __init__(self, policy: Optional[GuardPolicy] = None,
                 telemetry: Optional[StabilityTelemetry] = None):
        self.policy = policy or GuardPolicy()
        self.policy.validate()
        self.telemetry = telemetry or StabilityTelemetry()

    def check(self, name: str, values: Any) -> GuardResult:
        if not isinstance(name, str) or not name:
            raise GuardError("activation name must be a non-empty string")
        try:
            result = stability_guard(values, name=name, policy=self.policy)
        except NumericalInstabilityError as exc:
            # Record the failed check before propagating it.
            bad_stats = exc.stats
            failed = GuardResult(
                name=name, values=None, stats=bad_stats, output_stats=bad_stats,
                triggered=True, action="raise",
                replaced_nonfinite=bad_stats.n_nan + bad_stats.n_inf)
            self.telemetry.record(failed)
            raise
        self.telemetry.record(result)
        return result

    def check_layers(self, layers: Mapping[str, Any]) -> Dict[str, GuardResult]:
        results: Dict[str, GuardResult] = {}
        for name, values in layers.items():
            results[name] = self.check(name, values)
        return results

    @property
    def healthy(self) -> bool:
        return self.telemetry.healthy

    def snapshot(self) -> Dict[str, Any]:
        return {
            "policy": {"mode": self.policy.mode, "clamp_abs": self.policy.clamp_abs},
            "telemetry": self.telemetry.summary(),
        }


def main() -> int:
    """Run the ATLAS3-073 test suite and print the pass token on success."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parent / "test_stability_guard.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    clean = stability_guard([1.0, 2.0, 3.0], name="demo")
    assert clean.output_stats.finite
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
