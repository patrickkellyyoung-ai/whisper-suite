"""Pluggable ``ArchitectureRegistry`` for Whisper ATLAS (ATLAS-079).

Model architectures (llama, qwen2, ...) plug in as ``ModelArchitecture``
instances and are looked up by a *canonical architecture id*. Adding a new
architecture is one ``register()`` call from anywhere; no core runtime module
is edited, and importing this module pulls in nothing but ``atlas.errors`` and
``atlas.interfaces``.

Canonical ids
    ``canonical_arch_id`` is strip + lowercase, restricted to
    ``[a-z0-9][a-z0-9._-]*``. So ``"  LLaMA "`` and ``"llama"`` are the same
    architecture, which is how GGUF ``general.architecture`` and HuggingFace
    ``model_type`` values already spell it elsewhere in ATLAS (arch_normalize).

Registration is strict and atomic
    A plugin must be a ``ModelArchitecture`` *instance* whose ``arch_name()``
    is a valid id. Re-registering an id is an error unless ``replace=True``
    says so explicitly, so one plugin can never silently shadow another. All
    checks (id, aliases, collisions, optional ``required_tensors`` contract)
    run before anything is mutated: a rejected registration changes nothing.

Aliases
    ``aliases=("qwen2forcausallm",)`` makes extra ids resolve to the same
    plugin. An alias may not collide with another plugin's id or alias.

Lookup
    ``get`` returns the plugin or raises ``UnsupportedArchError`` listing what
    is registered; ``find`` returns None instead. ``validate_source`` detects
    the architecture from a tensor source's metadata and delegates to that
    plugin's own ``validate``.

The registry is an ordinary object (make as many as you like, e.g. one per
test); ``default_registry()`` is a lazily created shared instance, empty until
something registers into it.
"""

from __future__ import annotations

import re
import sys
import threading
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional

try:
    import atlas  # noqa: F401
except ImportError:  # run as a script: python atlas/arch/registry.py
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from atlas.errors import AtlasError, UnsupportedArchError  # noqa: E402
from atlas.interfaces import CompatibilityReport, ModelArchitecture, TensorSource  # noqa: E402

_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_METADATA_ARCH_KEYS = ("general.architecture", "model_type", "architecture")


class ArchitectureRegistryError(AtlasError):
    """Base class for registry misuse (bad plugin, duplicate id, ...)."""

    def __init__(self, message: str, cause: Optional[str] = None) -> None:
        super().__init__(code="ARCH_REGISTRY", subsystem="ARCH", message=message, cause=cause)


class InvalidArchitectureError(ArchitectureRegistryError):
    """The plugin or id does not satisfy the registration contract."""


class DuplicateArchitectureError(ArchitectureRegistryError):
    """The id or alias is already taken (pass ``replace=True`` to replace an id)."""


def canonical_arch_id(name: Any) -> str:
    """Return the canonical id for ``name`` or raise ``InvalidArchitectureError``."""
    if not isinstance(name, str):
        raise InvalidArchitectureError("architecture id must be a string", cause=f"got {type(name).__name__}")
    key = name.strip().lower()
    if not key:
        raise InvalidArchitectureError("architecture id must not be empty")
    if not _ID_RE.fullmatch(key):
        raise InvalidArchitectureError(
            "architecture id has invalid characters", cause=f"{name!r} must match [a-z0-9][a-z0-9._-]*")
    return key


def detect_arch_id(metadata: Mapping[str, Any]) -> Optional[str]:
    """Canonical architecture id found in source metadata, or None.

    Looks at ``general.architecture`` (GGUF), then ``model_type`` and
    ``architecture`` (HuggingFace-style); the first usable string wins.
    """
    for key in _METADATA_ARCH_KEYS:
        value = metadata.get(key) if isinstance(metadata, Mapping) else None
        if isinstance(value, str):
            try:
                return canonical_arch_id(value)
            except InvalidArchitectureError:
                continue
    return None


class ArchitectureRegistry:
    """Thread-safe registry of ``ModelArchitecture`` plugins keyed by canonical id."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: Dict[str, ModelArchitecture] = {}
        self._aliases: Dict[str, str] = {}  # alias id -> canonical id

    # -- registration ----------------------------------------------------------
    def register(
        self,
        plugin: ModelArchitecture,
        *,
        aliases: Iterable[str] = (),
        replace: bool = False,
        sample_config: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Register ``plugin``; return its canonical id.

        ``sample_config`` (optional) is passed to ``plugin.required_tensors`` to
        check at registration time that it returns a list of unique non-empty
        tensor-name strings.
        """
        if isinstance(plugin, type):
            raise InvalidArchitectureError(
                "register an instance, not a class", cause=f"{plugin.__name__} is a class; use plugin() or instantiate it")
        if not isinstance(plugin, ModelArchitecture):
            raise InvalidArchitectureError(
                "plugin must be a ModelArchitecture", cause=f"got {type(plugin).__name__}")
        arch_id = canonical_arch_id(plugin.arch_name())
        alias_ids = self._canonical_aliases(arch_id, aliases)
        if sample_config is not None:
            self._check_required_tensors(plugin, sample_config)

        with self._lock:  # everything below is check-then-mutate under one lock
            if arch_id in self._aliases:
                raise DuplicateArchitectureError(
                    "id is already an alias", cause=f"{arch_id!r} is an alias of {self._aliases[arch_id]!r}")
            if arch_id in self._plugins and not replace:
                raise DuplicateArchitectureError(
                    "architecture already registered",
                    cause=f"{arch_id!r} is taken by {type(self._plugins[arch_id]).__name__}; pass replace=True to replace it")
            for alias in alias_ids:
                if alias in self._plugins:
                    raise DuplicateArchitectureError("alias collides with an architecture id", cause=f"{alias!r}")
                owner = self._aliases.get(alias)
                if owner is not None and owner != arch_id:
                    raise DuplicateArchitectureError(
                        "alias already points at another architecture", cause=f"{alias!r} -> {owner!r}")
            if replace:  # the replaced plugin's old aliases go with it
                for old_alias in [a for a, owner in self._aliases.items() if owner == arch_id]:
                    del self._aliases[old_alias]
            self._plugins[arch_id] = plugin
            for alias in alias_ids:
                self._aliases[alias] = arch_id
        return arch_id

    def plugin(self, cls: Optional[type] = None, *, aliases: Iterable[str] = (), replace: bool = False,
               sample_config: Optional[Mapping[str, Any]] = None) -> Any:
        """Class decorator: instantiate (no arguments) and register, return the class.

        Usable as ``@registry.plugin`` or ``@registry.plugin(aliases=("x",))``.
        """
        def decorate(target: type) -> type:
            if not (isinstance(target, type) and issubclass(target, ModelArchitecture)):
                raise InvalidArchitectureError("decorated object must be a ModelArchitecture subclass")
            self.register(target(), aliases=aliases, replace=replace, sample_config=sample_config)
            return target

        return decorate(cls) if cls is not None else decorate

    def unregister(self, arch_id: str) -> ModelArchitecture:
        """Remove a plugin (by id or alias) and every alias pointing at it; return it."""
        with self._lock:
            canonical = self._resolve(arch_id)
            if canonical is None:
                raise UnsupportedArchError(cause=self._unknown_message(arch_id))
            for alias in [a for a, owner in self._aliases.items() if owner == canonical]:
                del self._aliases[alias]
            return self._plugins.pop(canonical)

    # -- lookup ----------------------------------------------------------------
    def get(self, arch_id: Any) -> ModelArchitecture:
        plugin = self.find(arch_id)
        if plugin is None:
            raise UnsupportedArchError(cause=self._unknown_message(arch_id))
        return plugin

    def find(self, arch_id: Any) -> Optional[ModelArchitecture]:
        with self._lock:
            canonical = self._resolve(arch_id)
            return self._plugins.get(canonical) if canonical is not None else None

    def resolve_id(self, arch_id: Any) -> Optional[str]:
        """Canonical id that ``arch_id`` (id or alias) refers to, else None."""
        with self._lock:
            return self._resolve(arch_id)

    def ids(self) -> List[str]:
        """Sorted canonical ids (a copy)."""
        with self._lock:
            return sorted(self._plugins)

    def aliases(self) -> Dict[str, str]:
        """alias -> canonical id (a copy)."""
        with self._lock:
            return dict(self._aliases)

    def __len__(self) -> int:
        with self._lock:
            return len(self._plugins)

    def __contains__(self, arch_id: Any) -> bool:
        return self.find(arch_id) is not None

    def __iter__(self) -> Iterator[str]:
        return iter(self.ids())

    # -- validation ------------------------------------------------------------
    def validate_source(self, source: TensorSource, *, arch_id: Optional[str] = None) -> CompatibilityReport:
        """Validate ``source`` with the plugin for its architecture.

        The architecture comes from ``arch_id`` if given, else from the source
        metadata (see ``detect_arch_id``). Raises ``UnsupportedArchError`` when
        none is detected or none is registered.
        """
        if arch_id is None:
            arch_id = detect_arch_id(source.metadata())
            if arch_id is None:
                raise UnsupportedArchError(
                    cause=f"no architecture found in source metadata (looked at {', '.join(_METADATA_ARCH_KEYS)})")
        plugin = self.get(arch_id)
        report = plugin.validate(source)
        if not isinstance(report, CompatibilityReport):
            raise InvalidArchitectureError(
                "plugin.validate must return a CompatibilityReport",
                cause=f"{type(plugin).__name__}.validate returned {type(report).__name__}")
        return report

    # -- internals -------------------------------------------------------------
    def _resolve(self, arch_id: Any) -> Optional[str]:
        try:
            key = canonical_arch_id(arch_id)
        except InvalidArchitectureError:
            return None
        if key in self._plugins:
            return key
        return self._aliases.get(key)

    def _unknown_message(self, arch_id: Any) -> str:
        known = ", ".join(sorted(self._plugins)) or "none registered"
        return f"architecture {arch_id!r} is not registered; known: {known}"

    @staticmethod
    def _canonical_aliases(arch_id: str, aliases: Iterable[str]) -> List[str]:
        if isinstance(aliases, str):
            raise InvalidArchitectureError("aliases must be an iterable of ids, not a single string")
        out: List[str] = []
        for alias in aliases:
            key = canonical_arch_id(alias)
            if key == arch_id or key in out:
                continue  # naming yourself, or listing an alias twice, is harmless
            out.append(key)
        return out

    @staticmethod
    def _check_required_tensors(plugin: ModelArchitecture, sample_config: Mapping[str, Any]) -> None:
        names = plugin.required_tensors(dict(sample_config))
        if not isinstance(names, list):
            raise InvalidArchitectureError(
                "required_tensors must return a list", cause=f"got {type(names).__name__}")
        for item in names:
            if not isinstance(item, str) or not item:
                raise InvalidArchitectureError(
                    "required_tensors entries must be non-empty strings", cause=f"got {item!r}")
        if len(set(names)) != len(names):
            raise InvalidArchitectureError("required_tensors must not repeat a tensor name")


_default: Optional[ArchitectureRegistry] = None
_default_lock = threading.Lock()


def default_registry() -> ArchitectureRegistry:
    """The shared registry (created on first use, empty until something registers)."""
    global _default
    with _default_lock:
        if _default is None:
            _default = ArchitectureRegistry()
        return _default


def main() -> int:
    """Self-check: register a minimal dummy architecture and validate it."""
    from atlas.interfaces import CompatibilityLevel, TensorInfo

    class _DummyArch(ModelArchitecture):
        def arch_name(self) -> str:
            return "Dummy-Test"

        def required_tensors(self, config: dict) -> List[str]:
            return ["embed.weight", "out.weight"]

        def validate(self, source: TensorSource) -> CompatibilityReport:
            have = {t.name for t in source.list_tensors()}
            missing = [n for n in self.required_tensors({}) if n not in have]
            return CompatibilityReport(
                format_name=source.format_name(),
                architecture=None if missing else self.arch_name().lower(),
                level=CompatibilityLevel.PARSED if missing else CompatibilityLevel.TENSORS_SUPPORTED,
                supported=not missing,
                reasons=[f"missing {n}" for n in missing],
            )

    class _Source(TensorSource):
        def __init__(self, names: List[str]) -> None:
            self._names = names

        def format_name(self) -> str:
            return "mem"

        def metadata(self) -> dict:
            return {"general.architecture": "DUMMY-test"}

        def list_tensors(self) -> List[TensorInfo]:
            return [TensorInfo(n, (1,), "F32", 0, 4, "mem") for n in self._names]

        def read_tensor_view(self, name: str) -> memoryview:
            return memoryview(b"\x00\x00\x00\x00")

        def close(self) -> None:
            pass

    registry = ArchitectureRegistry()
    arch_id = registry.register(_DummyArch(), aliases=["dummy"], sample_config={})
    checks = [
        ("registers under its canonical id", arch_id == "dummy-test" and registry.ids() == ["dummy-test"]),
        ("lookup is case/space/alias tolerant", registry.get(" DUMMY-TEST ") is registry.get("dummy")),
        ("complete source validates supported", registry.validate_source(_Source(["embed.weight", "out.weight"])).supported),
        ("incomplete source reports missing tensor",
         registry.validate_source(_Source(["embed.weight"])).reasons == ["missing out.weight"]),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in checks):
        print("ATLAS079_ARCH_REGISTRY_FAIL")
        return 1
    print(f"ATLAS079_ARCH_REGISTRY_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
