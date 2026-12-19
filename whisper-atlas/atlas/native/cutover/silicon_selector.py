"""ATLAS3-165: Auto-detect & select best native silicon device (CUDA -> wgpu/Vulkan -> CPU).

Cutover layer over ``atlas.silicon.engine.AtlasPureSiliconEngine``
(SILICON-100): probes every backend, scores them, and selects the
best available one for a workload profile:

* Preference order is **cuda -> wgpu (Vulkan) -> cpu**, matching
  ``app_integration.resolve_default_backend`` semantics but with
  scoring: Vulkan-present hosts rank wgpu second; hip/metal only
  ever win on their native platforms.
* Each candidate is **verified live** by executing a real vector-add
  through its engine (``probe_backend``), not trusted on probe
  presence alone; verification failures demote the backend.
* ``select_device`` returns a :class:`DeviceSelection` (backend,
  engine, score, evidence trail).  Preferences: explicit name >
  ``ATLAS_GGUF_BACKEND`` env > ``preferred`` argument > auto.
* ``verify_parity`` executes add+RMSNorm on two backends and
  asserts numerical agreement (the cross-GPU parity cutover gate).

No external inference server is spawned anywhere in this module.
"""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

from atlas.silicon.engine import PREFERENCE, AtlasPureSiliconEngine, EngineError

__all__ = [
    "SiliconDeviceSelector", "DeviceSelection", "BackendScore",
    "SelectorError", "select_device", "verify_parity", "CUTOVER_ORDER",
]

# v3 cutover preference: CUDA first, cross-vendor wgpu (Vulkan/DX12/
# Metal) second, CPU last. hip/metal are probed but never outrank a
# working CUDA/wgpu engine off their native platforms.
CUTOVER_ORDER = ("cuda", "wgpu", "cpu", "hip", "metal")
_ENV_VAR = "ATLAS_GGUF_BACKEND"


class SelectorError(EngineError):
    pass


@dataclass
class BackendScore:
    backend: str
    available: bool
    verified: bool = False
    detail: str = ""
    probe_ms: Optional[float] = None
    score: float = 0.0

    def to_dict(self):
        return {"backend": self.backend, "available": self.available,
                "verified": self.verified, "detail": self.detail,
                "probe_ms": self.probe_ms, "score": self.score}


@dataclass
class DeviceSelection:
    backend: str
    engine: AtlasPureSiliconEngine
    scores: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    requested: Optional[str] = None

    def to_dict(self):
        return {"backend": self.backend, "requested": self.requested,
                "evidence": list(self.evidence),
                "scores": [s.to_dict() for s in self.scores]}


class SiliconDeviceSelector:
    def __init__(self, env: Optional[dict] = None, verify: bool = True,
                 n_probe: int = 2048):
        self.env = os.environ if env is None else env
        self.verify = verify
        self.n_probe = n_probe

    # -- probing ------------------------------------------------------
    def _probe_engine(self) -> AtlasPureSiliconEngine:
        # cpu probe is free and always available; use it as the census source
        return AtlasPureSiliconEngine(backend="cpu")

    def probe_all(self, verify: Optional[bool] = None) -> list:
        verify = self.verify if verify is None else verify
        census = self._probe_engine()
        infos = {i.name: i for i in census.backends()}
        scores: list = []
        rng = np.random.default_rng(1234)
        a_np = rng.standard_normal(self.n_probe).astype(np.float32)
        b_np = rng.standard_normal(self.n_probe).astype(np.float32)
        for backend in CUTOVER_ORDER:
            info = infos.get(backend)
            if info is None or not info.available:
                scores.append(BackendScore(
                    backend, False,
                    detail=info.detail if info else "not probed"))
                continue
            sc = BackendScore(backend, True, detail=info.detail)
            if verify and backend in ("cuda", "wgpu", "cpu"):
                t0 = time.perf_counter()
                try:
                    eng = AtlasPureSiliconEngine(backend=backend)
                    if backend == "wgpu":
                        got = np.asarray(eng.elementwise_add(a_np, b_np), dtype=np.float32)
                    elif backend == "cuda":
                        ta = torch.tensor(a_np, device="cuda:0")
                        tb = torch.tensor(b_np, device="cuda:0")
                        got = eng.elementwise_add(ta, tb).cpu().numpy()
                    else:
                        got = np.asarray(
                            eng.elementwise_add(torch.tensor(a_np),
                                                torch.tensor(b_np)).numpy(),
                            dtype=np.float32)
                    ref = a_np + b_np
                    sc.verified = bool(np.max(np.abs(got - ref)) < 1e-3)
                    sc.detail += f" | live add verified={sc.verified}"
                except Exception as exc:  # noqa: BLE001 - demote, never crash selection
                    sc.verified = False
                    sc.detail += f" | verify failed: {exc}"
                sc.probe_ms = round((time.perf_counter() - t0) * 1000, 2)
            scores.append(sc)
        return self._apply_scores(scores)

    def _apply_scores(self, scores: list) -> list:
        # rank bonus: earlier in CUTOVER_ORDER wins; verified backends only
        # count as selectable, unverified-but-available rank below them.
        for rank, sc in enumerate(scores):
            base = (len(scores) - rank) * 10.0
            sc.score = base + (5.0 if sc.verified else 0.0)
            if not sc.available:
                sc.score = -1.0
        return scores

    def selectable(self, scores: Sequence[BackendScore]) -> list:
        return [s for s in scores if s.available and s.verified]

    # -- selection --------------------------------------------------------
    def _resolve_requested(self, preferred: Optional[str]) -> Optional[str]:
        req = preferred or self.env.get(_ENV_VAR)
        if req is None:
            return None
        req = str(req).strip().lower()
        if req in ("auto", "pure-silicon", "silicon"):
            return None
        if req not in PREFERENCE:
            raise SelectorError(
                f"invalid {_ENV_VAR}={req!r}; expected one of {PREFERENCE}")
        return req

    def select(self, preferred: Optional[str] = None, verify: Optional[bool] = None,
               require_verified: bool = True) -> DeviceSelection:
        requested = self._resolve_requested(preferred)
        scores = self.probe_all(verify=verify)
        by_name = {s.backend: s for s in scores}
        evidence: list = []
        if requested is not None:
            sc = by_name.get(requested)
            if sc is None or not sc.available:
                raise SelectorError(
                    f"backend {requested!r} requested but unavailable: "
                    f"{sc.detail if sc else 'unknown'}")
            if require_verified and not sc.verified and requested in ("cuda", "wgpu", "cpu"):
                raise SelectorError(
                    f"backend {requested!r} failed live verification: {sc.detail}")
            evidence.append(f"explicit preference {requested!r} honored (verified={sc.verified})")
            return DeviceSelection(requested, AtlasPureSiliconEngine(backend=requested),
                                   scores, evidence, requested)
        candidates = self.selectable(scores) if require_verified else \
            [s for s in scores if s.available]
        if not candidates:
            # fall back to any available backend (cpu always available)
            candidates = [s for s in scores if s.available]
        if not candidates:
            raise SelectorError("no silicon backend available (even CPU probe failed)")
        best = max(candidates, key=lambda s: s.score)
        evidence.append(
            f"auto-selected {best.backend} (score {best.score}, verified={best.verified}) "
            f"over {[s.backend for s in candidates]}")
        return DeviceSelection(best.backend, AtlasPureSiliconEngine(backend=best.backend),
                               scores, evidence, None)


def select_device(preferred: Optional[str] = None, env: Optional[dict] = None,
                  verify: bool = True) -> DeviceSelection:
    return SiliconDeviceSelector(env=env, verify=verify).select(preferred=preferred)


def verify_parity(backend_a: str, backend_b: str, n: int = 4096,
                  seed: int = 99) -> dict:
    """Execute add+RMSNorm on two backends; assert numerical agreement."""
    rng = np.random.default_rng(seed)
    a_np = rng.standard_normal(n).astype(np.float32)
    b_np = rng.standard_normal(n).astype(np.float32)
    x_np = rng.standard_normal((4, 128)).astype(np.float32)
    w_np = rng.standard_normal(128).astype(np.float32)

    def run(backend):
        eng = AtlasPureSiliconEngine(backend=backend)
        if backend == "wgpu":
            add = np.asarray(eng.elementwise_add(a_np, b_np), dtype=np.float32)
            rms = np.asarray(eng.rmsnorm(x_np, w_np), dtype=np.float32)
        elif backend == "cuda":
            ta = torch.tensor(a_np, device="cuda:0"); tb = torch.tensor(b_np, device="cuda:0")
            add = eng.elementwise_add(ta, tb).cpu().numpy()
            rms = eng.rmsnorm(torch.tensor(x_np, device="cuda:0"),
                              torch.tensor(w_np, device="cuda:0")).cpu().numpy()
        else:
            add = eng.elementwise_add(torch.tensor(a_np), torch.tensor(b_np)).numpy()
            rms = eng.rmsnorm(torch.tensor(x_np), torch.tensor(w_np)).numpy()
        return add, rms

    add_a, rms_a = run(backend_a)
    add_b, rms_b = run(backend_b)
    add_diff = float(np.max(np.abs(add_a - add_b)))
    rms_diff = float(np.max(np.abs(rms_a - rms_b)))
    tol = 1e-3
    return {"backend_a": backend_a, "backend_b": backend_b,
            "add_max_diff": add_diff, "rmsnorm_max_diff": rms_diff,
            "parity": add_diff < tol and rms_diff < 1e-4,
            "tolerance": tol}
