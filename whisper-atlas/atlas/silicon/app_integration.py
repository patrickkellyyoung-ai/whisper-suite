"""SILICON-116: switch the ATLAS app default GGUF backend to the Pure-Silicon engine.

Integration layer between ``atlas/api/app.py``'s backend registry
(``atlas.backends.registry``) and the SILICON-100
:class:`~atlas.silicon.engine.AtlasPureSiliconEngine` facade:

* :func:`resolve_default_backend` - env override
  (``ATLAS_GGUF_BACKEND=cuda|hip|metal|wgpu|cpu|pure-silicon``) else
  the facade's auto preference order.
* :func:`build_engine` - construct the selected facade engine.
* :class:`PureSiliconBackend` - an ``ExecutionBackend`` adapter
  registrable in ``BackendRegistry`` (name ``"pure-silicon"``) whose
  availability/device_info come from live facade probes.  Its
  load_model returns an engine handle; forward() routes tensor work
  through the facade's live ops for the small observable surface and
  raises EngineError for autoregressive GGUF decoding, which the app
  routes via :func:`gguf_loader_decision` to the existing plugin
  path - honestly, no fake inference.
* :func:`gguf_loader_decision` - mirrors app.py's GGUF loader choice:
  large GGUF models prefer the pure-silicon/zero-copy CUDA path when
  the selected silicon backend is cuda/wgpu.
* :func:`describe_for_dashboard` - JSON-ready backend summary for the
  ``/v1/silicon/backends`` dashboard endpoint.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional

from atlas.backends.registry import BackendRegistry
from atlas.interfaces import ExecutionBackend
from atlas.silicon.engine import PREFERENCE, AtlasPureSiliconEngine, EngineError

__all__ = [
    "PureSiliconBackend", "resolve_default_backend", "build_engine",
    "describe_for_dashboard", "gguf_loader_decision",
    "register_pure_silicon", "attach_to_app", "IntegrationError",
]

ENV_VAR = "ATLAS_GGUF_BACKEND"
_AUTO_ALIASES = ("pure-silicon", "auto", "silicon")


class IntegrationError(EngineError):
    pass


def resolve_default_backend(env: Optional[Mapping] = None,
                            prefer: Optional[str] = None) -> str:
    """Resolve the effective backend name.

    Precedence: explicit `prefer` > $ATLAS_GGUF_BACKEND > auto
    (facade preference order, first available).  ``pure-silicon`` and
    ``auto`` in either slot mean the auto order.
    """
    env = os.environ if env is None else env
    requested = prefer or env.get(ENV_VAR) or None
    if requested is not None:
        requested = str(requested).strip().lower()
        if requested in _AUTO_ALIASES:
            requested = None
        elif requested not in PREFERENCE:
            raise IntegrationError(
                f"invalid {ENV_VAR}={requested!r}; expected one of "
                f"{PREFERENCE} or {'/'.join(_AUTO_ALIASES)}")
    if requested is not None:
        return requested
    engine = AtlasPureSiliconEngine()
    return engine.backend


def build_engine(backend: Optional[str] = None,
                 env: Optional[Mapping] = None) -> AtlasPureSiliconEngine:
    """Build the facade engine for the resolved default backend."""
    resolved = resolve_default_backend(env=env, prefer=backend)
    return AtlasPureSiliconEngine(backend=resolved)


def describe_for_dashboard(env: Optional[Mapping] = None) -> dict:
    selected = resolve_default_backend(env=env)
    probe = AtlasPureSiliconEngine(backend="cpu")  # cpu probe is free/always available
    return {
        "selected_backend": selected,
        "preference": list(PREFERENCE),
        "backends": [
            {"name": info.name, "available": info.available, "detail": info.detail}
            for info in probe.backends()
        ],
        "env_var": ENV_VAR,
    }


def gguf_loader_decision(model_format: str, total_bytes: int,
                         engine: Optional[AtlasPureSiliconEngine] = None,
                         find_engine_available: bool = False) -> str:
    """Mirror app.py's GGUF loader choice with the pure-silicon switch.

    Returns "pure-silicon" when the model is GGUF, large enough for the
    zero-copy path (>= 50 MB, as in app.py), the selected silicon
    backend is cuda/wgpu, and a native engine probe is available;
    otherwise "existing" (the app's current loader chain).
    """
    if str(model_format).lower() != "gguf":
        return "existing"
    if total_bytes < 50 * 1024 * 1024:
        return "existing"
    backend = engine.backend if engine is not None else resolve_default_backend()
    if backend in ("cuda", "wgpu") and find_engine_available:
        return "pure-silicon"
    return "existing"


class PureSiliconBackend(ExecutionBackend):
    """ExecutionBackend adapter over AtlasPureSiliconEngine.

    Availability and device_info are live facade probes.  load_model
    binds an engine handle; forward() supports the facade's tensor-op
    surface only via explicit ops on the app side - autoregressive
    GGUF decoding is routed by gguf_loader_decision, and calling
    forward() here raises EngineError rather than faking inference.
    """

    def __init__(self, engine: Optional[AtlasPureSiliconEngine] = None,
                 env: Optional[Mapping] = None):
        self._engine = engine
        self._env = env
        self._probe_error: Optional[str] = None
        if self._engine is None:
            try:
                self._engine = build_engine(env=env)
            except Exception as exc:  # noqa: BLE001 - availability probe must not crash
                self._probe_error = str(exc)

    @property
    def engine(self) -> Optional[AtlasPureSiliconEngine]:
        return self._engine

    def name(self) -> str:
        return "pure-silicon"

    def is_available(self) -> bool:
        return self._engine is not None

    def device_info(self) -> dict[str, Any]:
        if self._engine is None:
            return {"name": self.name(), "device": "none", "available": False,
                    "unavailable_reason": self._probe_error}
        infos = {i.name: i for i in self._engine.backends()}
        selected = infos.get(self._engine.backend)
        return {
            "name": self.name(),
            "device": self._engine.backend,
            "available": True,
            "selected_backend": self._engine.backend,
            "detail": selected.detail if selected else "",
            "backends": {n: i.available for n, i in infos.items()},
        }

    def load_model(self, source, profile):
        if self._engine is None:
            raise EngineError(
                f"pure-silicon backend unavailable: {self._probe_error}")
        return {"engine": self._engine, "source": source, "profile": dict(profile or {})}

    def unload_model(self, handle) -> None:
        return None

    def forward(self, handle, token_ids, kv_cache=None):
        raise EngineError(
            "pure-silicon facade provides tensor ops (add/rmsnorm), not "
            "autoregressive GGUF decoding; route GGUF loads through "
            "gguf_loader_decision()")


def register_pure_silicon(registry: BackendRegistry,
                          backend: Optional[PureSiliconBackend] = None,
                          *, replace: bool = False) -> PureSiliconBackend:
    """Register (or replace) the pure-silicon backend in a registry."""
    instance = backend or PureSiliconBackend()
    return registry.register(instance, replace=replace)


def attach_to_app(app_module, env: Optional[Mapping] = None) -> AtlasPureSiliconEngine:
    """Switch an app module's default backend: build the engine for the
    resolved default and stash it as ``PURE_SILICON_ENGINE`` (plus the
    dashboard description) on the module for route handlers to use.
    Returns the engine.  This is the one-line bootstrap the server
    entrypoint calls; app.py itself is not edited by this module."""
    engine = build_engine(env=env)
    app_module.PURE_SILICON_ENGINE = engine
    app_module.PURE_SILICON_BACKEND_INFO = describe_for_dashboard(env=env)
    return engine
