"""Example 5: game-loop ECS math benchmark with SIMD lanes (WHISP2-026-R2).

An entity-component world stored as structure-of-arrays (position x/y, velocity
x/y). One game-loop tick integrates every entity and keeps it inside the play field:

    x' = clamp(fma(vx, dt, x), 0, width)
    y' = clamp(fma(vy, dt, y), 0, height)

``step_scalar`` is the plain per-entity reference. ``step_simd`` processes entities
four at a time through ``Vec4f`` lanes from ``whisper_lang.v2_ai.simd_types``, with
a scalar tail for the remainder. ``verify`` checks the SIMD tick against the
reference lane for lane, and ``benchmark`` times both paths.

Run ``python ex_simd_ecs.py`` for the demo and self-check (prints WHISP2_026_OK).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.v2_ai.simd_types import Vec4f, simd_clamp, simd_fma

PASS_TOKEN = "WHISP2_026_OK"
LANES = 4


class EcsError(ValueError):
    """Raised for invalid worlds, ticks or verification inputs."""


@dataclass
class World:
    """Structure-of-arrays entity store. All component lists share one length."""

    px: list[float] = field(default_factory=list)
    py: list[float] = field(default_factory=list)
    vx: list[float] = field(default_factory=list)
    vy: list[float] = field(default_factory=list)
    width: float = 1000.0
    height: float = 1000.0

    def __post_init__(self) -> None:
        n = len(self.px)
        if not (len(self.py) == len(self.vx) == len(self.vy) == n):
            raise EcsError("all component arrays must have the same length")
        if not (self.width > 0 and self.height > 0):
            raise EcsError("play field must have positive width and height")
        for name in ("px", "py", "vx", "vy"):
            if not all(isinstance(v, float) for v in getattr(self, name)):
                raise EcsError(f"{name} must contain floats")

    def __len__(self) -> int:
        return len(self.px)

    def copy(self) -> "World":
        return World(list(self.px), list(self.py), list(self.vx), list(self.vy),
                     self.width, self.height)


def random_world(n: int, seed: int = 0, width: float = 1000.0, height: float = 1000.0) -> World:
    if n < 0:
        raise EcsError("entity count must be non-negative")
    rng = random.Random(seed)
    return World(
        px=[rng.uniform(0.0, width) for _ in range(n)],
        py=[rng.uniform(0.0, height) for _ in range(n)],
        vx=[rng.uniform(-50.0, 50.0) for _ in range(n)],
        vy=[rng.uniform(-50.0, 50.0) for _ in range(n)],
        width=width,
        height=height,
    )


def _check_dt(dt: float) -> float:
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not dt > 0:
        raise EcsError("dt must be a positive number")
    return float(dt)


def step_scalar(world: World, dt: float) -> None:
    """Reference tick, one entity at a time (mutates ``world``)."""
    dt = _check_dt(dt)
    for i in range(len(world)):
        x = world.px[i] + world.vx[i] * dt
        y = world.py[i] + world.vy[i] * dt
        world.px[i] = min(max(x, 0.0), world.width)
        world.py[i] = min(max(y, 0.0), world.height)


def step_simd(world: World, dt: float) -> None:
    """SIMD tick: four entities per Vec4f group, scalar tail (mutates ``world``)."""
    dt = _check_dt(dt)
    n = len(world)
    zero = Vec4f.zeros()
    w_vec = Vec4f.splat(world.width)
    h_vec = Vec4f.splat(world.height)
    dt_vec = Vec4f.splat(dt)
    main = n - n % LANES
    for base in range(0, main, LANES):
        sl = slice(base, base + LANES)
        vx = Vec4f(world.vx[sl])
        vy = Vec4f(world.vy[sl])
        x = simd_fma(vx, dt_vec, Vec4f(world.px[sl]))
        y = simd_fma(vy, dt_vec, Vec4f(world.py[sl]))
        x = simd_clamp(x, zero, w_vec)
        y = simd_clamp(y, zero, h_vec)
        world.px[sl] = list(x.lanes)
        world.py[sl] = list(y.lanes)
    for i in range(main, n):
        x = world.px[i] + world.vx[i] * dt
        y = world.py[i] + world.vy[i] * dt
        world.px[i] = min(max(x, 0.0), world.width)
        world.py[i] = min(max(y, 0.0), world.height)


def verify(world: World, dt: float, steps: int = 1, tol: float = 1e-9) -> float:
    """Run ``steps`` ticks on both paths and return the largest absolute lane difference.

    Raises ``EcsError`` if any lane differs by more than ``tol``.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise EcsError("steps must be a positive integer")
    ref = world.copy()
    simd = world.copy()
    for _ in range(steps):
        step_scalar(ref, dt)
        step_simd(simd, dt)
    worst = 0.0
    for a, b in ((ref.px, simd.px), (ref.py, simd.py)):
        for u, v in zip(a, b):
            worst = max(worst, abs(u - v))
    if worst > tol:
        raise EcsError(f"SIMD and scalar ticks diverge by {worst:.3e} (tolerance {tol:.1e})")
    return worst


def benchmark(n: int = 20000, steps: int = 20, dt: float = 1 / 60, seed: int = 1) -> dict:
    """Time scalar and SIMD ticks on the same world; returns per-tick timings in ms."""
    base = random_world(n, seed=seed)
    timings = {}
    for name, fn in (("scalar", step_scalar), ("simd", step_simd)):
        w = base.copy()
        start = time.perf_counter()
        for _ in range(steps):
            fn(w, dt)
        timings[name] = (time.perf_counter() - start) * 1000.0 / steps
    timings["entities"] = n
    timings["steps"] = steps
    return timings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entities", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--bench", action="store_true", help="print scalar vs SIMD timings")
    args = parser.parse_args(argv)

    world = random_world(args.entities, seed=42)
    worst = verify(world, 1 / 60, steps=args.steps)
    print(f"verified {args.entities} entities x {args.steps} ticks; max lane diff {worst:.3e}")
    if args.bench:
        res = benchmark(n=args.entities, steps=args.steps)
        print(f"scalar {res['scalar']:.3f} ms/tick, simd {res['simd']:.3f} ms/tick")
    print(PASS_TOKEN + ": SIMD ECS tick matches scalar reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
