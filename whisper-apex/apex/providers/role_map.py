"""Specialist model assignments per agent role (APEX-024).

A multi-role agent should not send every job to one model. ``RoleModelMap``
binds each role - planner, coder, reviewer, researcher, verifier - to its own
``(provider, model)`` specialist and routes work accordingly:

    roles = RoleModelMap()
    roles.assign("planner", "atlas", "reasoner-14b", temperature=0.3)
    roles.assign("coder", "atlas", "coder-7b", temperature=0.1, max_tokens=2048)
    ...
    response = roles.generate("coder", messages, registry, task_id="t-42", audit=audit)

What it guarantees
    * **Distinct specialists.** By default no two roles may share the same
      ``(provider, model)``; assigning a duplicate raises ``MODEL_NOT_DISTINCT``
      naming the role that already owns it. (The same model *name* on two
      different providers counts as two different models.)
      ``require_distinct=False`` opts out for deployments with one model.
    * **Routing is exact.** ``generate`` / ``stream`` resolve the role to its
      assignment, fetch that provider from the ``ProviderRegistry``, and call
      it with that model: never another role's, never a default.
    * **Nothing is silently defaulted.** An unassigned role raises
      ``ROLE_UNASSIGNED``; a provider that is not registered, or a model the
      provider does not offer, raises before any call is made.
    * **Validation reports everything at once.** ``validate`` returns every
      problem (missing roles, unregistered providers, models not offered,
      capability shortfalls) instead of stopping at the first.
    * **Routing is auditable.** Pass an audit (e.g. ``RoutingAudit``) and a
      ``task_id`` and each successful call is recorded with reason ``role:<name>``.
      A failed call records nothing.

Per-role defaults for ``temperature`` / ``max_tokens`` are forwarded only when
set; otherwise the provider's own defaults apply. A per-call keyword wins over
the assignment.

Capability requirements are the defaults in ``ROLE_REQUIREMENTS`` (roles that
drive tools - coder, researcher, verifier - need tool support; every role needs
a minimum context window) and can be overridden per ``validate`` call.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

import sys

try:
    import apex  # noqa: F401
except ImportError:  # run as a script: python apex/providers/role_map.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from apex.contracts import ApexError, ChatMessage, GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.providers.base import ProviderRegistry  # noqa: E402

SCHEMA_VERSION = 1
_ASSIGNMENT_FIELDS = ("provider", "model", "temperature", "max_tokens")


class RoleMapError(ApexError):
    """Misuse or misconfiguration of the role map; ``code`` says which."""

    def __init__(self, code: str, message: str, *, cause: Optional[str] = None) -> None:
        super().__init__(code, message, recoverable=False, cause=cause)


class Role(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    REVIEWER = "reviewer"
    RESEARCHER = "researcher"
    VERIFIER = "verifier"

    @classmethod
    def parse(cls, value: Any) -> "Role":
        """Accept a ``Role`` or its name in any case / surrounding whitespace."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError:
                pass
        known = ", ".join(r.value for r in cls)
        raise RoleMapError("ROLE_UNKNOWN", f"unknown role {value!r}; known roles: {known}")


ALL_ROLES = tuple(Role)


@dataclass(frozen=True)
class RoleRequirement:
    """What a role needs from its model."""

    min_context: int = 4096
    needs_tools: bool = False


ROLE_REQUIREMENTS: Mapping[Role, RoleRequirement] = {
    Role.PLANNER: RoleRequirement(min_context=4096, needs_tools=False),
    Role.CODER: RoleRequirement(min_context=4096, needs_tools=True),
    Role.REVIEWER: RoleRequirement(min_context=4096, needs_tools=False),
    Role.RESEARCHER: RoleRequirement(min_context=4096, needs_tools=True),
    Role.VERIFIER: RoleRequirement(min_context=4096, needs_tools=True),
}


@dataclass(frozen=True)
class ModelAssignment:
    """One role's specialist: where it lives, which model, and optional sampling defaults."""

    role: Role
    provider: str
    model: str
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        for name in ("provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise RoleMapError("ASSIGNMENT_INVALID", f"{name} must be a non-empty string", cause=repr(value))
            object.__setattr__(self, name, value.strip())
        t = self.temperature
        if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 <= float(t) <= 2.0):
            raise RoleMapError("ASSIGNMENT_INVALID", "temperature must be a number from 0 to 2", cause=repr(t))
        m = self.max_tokens
        if m is not None and (isinstance(m, bool) or not isinstance(m, int) or m <= 0):
            raise RoleMapError("ASSIGNMENT_INVALID", "max_tokens must be a positive integer", cause=repr(m))

    @property
    def key(self) -> tuple:
        return (self.provider, self.model)

    def to_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model,
                "temperature": self.temperature, "max_tokens": self.max_tokens}


@dataclass(frozen=True)
class RoleProblem:
    role: Optional[Role]
    code: str
    message: str


def _model_ids(listing: Sequence[Mapping[str, Any]]) -> set:
    """Model ids from a provider's ``list_models()``; adapters name the field id, name or model."""
    ids = set()
    for entry in listing:
        if isinstance(entry, Mapping):
            for key in ("id", "name", "model"):
                if isinstance(entry.get(key), str):
                    ids.add(entry[key])
        elif isinstance(entry, str):
            ids.add(entry)
    return ids


class RoleModelMap:
    """Role -> specialist model assignments with exact routing."""

    def __init__(self, assignments: Optional[Mapping[Any, Any]] = None, *, require_distinct: bool = True) -> None:
        self._lock = threading.RLock()
        self._by_role: dict = {}
        self.require_distinct = bool(require_distinct)
        for role, spec in (assignments or {}).items():
            if isinstance(spec, ModelAssignment):
                self.assign(role, spec.provider, spec.model, temperature=spec.temperature, max_tokens=spec.max_tokens)
            elif isinstance(spec, Mapping):
                unknown = set(spec) - set(_ASSIGNMENT_FIELDS)
                if unknown:
                    raise RoleMapError("ASSIGNMENT_INVALID", f"unknown assignment fields {sorted(unknown)}")
                self.assign(role, spec.get("provider"), spec.get("model"),
                            temperature=spec.get("temperature"), max_tokens=spec.get("max_tokens"))
            else:
                provider, model = spec
                self.assign(role, provider, model)

    # -- configuring ---------------------------------------------------------------
    def assign(self, role: Any, provider: str, model: str, *, temperature: Optional[float] = None,
               max_tokens: Optional[int] = None, replace: bool = True) -> ModelAssignment:
        """Bind ``role`` to ``(provider, model)``. Atomic: a rejected call changes nothing."""
        r = Role.parse(role)
        new = ModelAssignment(r, provider, model, temperature, max_tokens)
        with self._lock:
            if r in self._by_role and not replace:
                raise RoleMapError("ROLE_ALREADY_ASSIGNED", f"role {r.value!r} is already assigned; pass replace=True")
            if self.require_distinct:
                for other, existing in self._by_role.items():
                    if other is not r and existing.key == new.key:
                        raise RoleMapError(
                            "MODEL_NOT_DISTINCT",
                            f"{new.provider}/{new.model} is already the specialist for {other.value!r}; "
                            f"roles need distinct models (or build the map with require_distinct=False)")
            self._by_role[r] = new
        return new

    def unassign(self, role: Any) -> ModelAssignment:
        r = Role.parse(role)
        with self._lock:
            if r not in self._by_role:
                raise RoleMapError("ROLE_UNASSIGNED", f"role {r.value!r} has no assignment")
            return self._by_role.pop(r)

    # -- looking up ---------------------------------------------------------------------
    def route(self, role: Any) -> ModelAssignment:
        r = Role.parse(role)
        with self._lock:
            found = self._by_role.get(r)
        if found is None:
            raise RoleMapError("ROLE_UNASSIGNED", f"role {r.value!r} has no assigned model",
                               cause=f"assigned: {', '.join(x.value for x in self.roles_assigned()) or 'none'}")
        return found

    def roles_assigned(self) -> list:
        with self._lock:
            return [r for r in ALL_ROLES if r in self._by_role]

    def missing_roles(self) -> list:
        with self._lock:
            return [r for r in ALL_ROLES if r not in self._by_role]

    def is_complete(self) -> bool:
        return not self.missing_roles()

    def models_in_use(self) -> list:
        with self._lock:
            return sorted({a.key for a in self._by_role.values()})

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_role)

    def __contains__(self, role: Any) -> bool:
        try:
            r = Role.parse(role)
        except RoleMapError:
            return False
        with self._lock:
            return r in self._by_role

    # -- validating against live providers -----------------------------------------------
    def validate(self, registry: Optional[ProviderRegistry] = None, *,
                 requirements: Optional[Mapping[Role, RoleRequirement]] = None,
                 require_complete: bool = True) -> list:
        """Every problem found, as ``RoleProblem`` rows (empty list = good). Never raises."""
        reqs = {**ROLE_REQUIREMENTS, **{Role.parse(k): v for k, v in (requirements or {}).items()}}
        problems: list = []
        if require_complete:
            for role in self.missing_roles():
                problems.append(RoleProblem(role, "ROLE_UNASSIGNED", f"role {role.value!r} has no assigned model"))
        if registry is None:
            return problems
        with self._lock:
            items = [(r, self._by_role[r]) for r in ALL_ROLES if r in self._by_role]
        for role, a in items:
            try:
                provider = registry.get(a.provider)
            except Exception as exc:
                problems.append(RoleProblem(role, "PROVIDER_NOT_REGISTERED",
                                            f"{role.value}: provider {a.provider!r} is not registered ({exc})"))
                continue
            try:
                offered = _model_ids(provider.list_models())
            except Exception as exc:
                problems.append(RoleProblem(role, "PROVIDER_UNAVAILABLE",
                                            f"{role.value}: {a.provider!r} could not list models ({exc})"))
                continue
            if a.model not in offered:
                problems.append(RoleProblem(role, "MODEL_NOT_OFFERED",
                                            f"{role.value}: {a.provider!r} does not offer {a.model!r} "
                                            f"(offers: {', '.join(sorted(offered)) or 'nothing'})"))
                continue
            try:
                caps: ProviderCapabilities = provider.capabilities(a.model)
            except Exception as exc:
                problems.append(RoleProblem(role, "CAPABILITIES_UNAVAILABLE",
                                            f"{role.value}: capabilities of {a.provider}/{a.model} unavailable ({exc})"))
                continue
            need = reqs[role]
            if need.needs_tools and not caps.supports_tools:
                problems.append(RoleProblem(role, "CAPABILITY_SHORTFALL",
                                            f"{role.value}: {a.provider}/{a.model} does not support tools"))
            if caps.context_length < need.min_context:
                problems.append(RoleProblem(role, "CAPABILITY_SHORTFALL",
                                            f"{role.value}: {a.provider}/{a.model} context {caps.context_length} "
                                            f"< required {need.min_context}"))
        return problems

    def ensure_valid(self, registry: Optional[ProviderRegistry] = None, **kwargs: Any) -> None:
        problems = self.validate(registry, **kwargs)
        if problems:
            raise RoleMapError("ROLE_MAP_INVALID", f"{len(problems)} problem(s) in the role map",
                               cause="; ".join(p.message for p in problems))

    # -- routing -------------------------------------------------------------------------
    def resolve(self, role: Any, registry: ProviderRegistry) -> tuple:
        """``(provider, assignment)`` for ``role``; raises if the provider or model is not really there."""
        a = self.route(role)
        try:
            provider = registry.get(a.provider)
        except Exception as exc:
            raise RoleMapError("PROVIDER_NOT_REGISTERED",
                               f"role {a.role.value!r} routes to provider {a.provider!r}, which is not registered",
                               cause=str(exc)) from exc
        offered = _model_ids(provider.list_models())
        if a.model not in offered:
            raise RoleMapError("MODEL_NOT_OFFERED",
                               f"role {a.role.value!r} routes to {a.provider}/{a.model}, which the provider does not offer",
                               cause=f"offers: {', '.join(sorted(offered)) or 'nothing'}")
        return provider, a

    @staticmethod
    def _call_kwargs(a: ModelAssignment, tools: Any, temperature: Optional[float], max_tokens: Optional[int]) -> dict:
        kw: dict = {"tools": tools}
        t = temperature if temperature is not None else a.temperature
        m = max_tokens if max_tokens is not None else a.max_tokens
        if t is not None:
            kw["temperature"] = t
        if m is not None:
            kw["max_tokens"] = m
        return kw

    def generate(self, role: Any, messages: list, registry: ProviderRegistry, *, tools: Optional[list] = None,
                 temperature: Optional[float] = None, max_tokens: Optional[int] = None,
                 task_id: Optional[str] = None, audit: Any = None) -> GenerationResponse:
        """Run ``messages`` on ``role``'s specialist and return its response."""
        if audit is not None and not (isinstance(task_id, str) and task_id.strip()):
            raise RoleMapError("AUDIT_NEEDS_TASK", "an audit was given but task_id is missing")
        provider, a = self.resolve(role, registry)
        started = time.perf_counter()
        response = provider.generate(a.model, messages, **self._call_kwargs(a, tools, temperature, max_tokens))
        if audit is not None:
            audit.record(task_id, provider=a.provider, model=a.model, reason=f"role:{a.role.value}",
                         latency_ms=(time.perf_counter() - started) * 1000.0)
        return response

    def stream(self, role: Any, messages: list, registry: ProviderRegistry, *, tools: Optional[list] = None,
               temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> Iterator[str]:
        """Stream ``role``'s specialist; routing and checks happen now, before the first chunk."""
        provider, a = self.resolve(role, registry)
        return provider.stream(a.model, messages, **self._call_kwargs(a, tools, temperature, max_tokens))

    # -- persistence ---------------------------------------------------------------------
    def to_dict(self) -> dict:
        with self._lock:
            return {"version": SCHEMA_VERSION, "require_distinct": self.require_distinct,
                    "roles": {r.value: self._by_role[r].to_dict() for r in ALL_ROLES if r in self._by_role}}

    @classmethod
    def from_dict(cls, data: Any) -> "RoleModelMap":
        if not isinstance(data, Mapping):
            raise RoleMapError("CONFIG_INVALID", "role map config must be an object")
        if data.get("version") != SCHEMA_VERSION:
            raise RoleMapError("CONFIG_INVALID", f"unsupported role map version {data.get('version')!r}")
        extra = set(data) - {"version", "require_distinct", "roles"}
        if extra:
            raise RoleMapError("CONFIG_INVALID", f"unknown config keys {sorted(extra)}")
        roles = data.get("roles")
        if not isinstance(roles, Mapping):
            raise RoleMapError("CONFIG_INVALID", "config needs a 'roles' object")
        require_distinct = data.get("require_distinct", True)
        if not isinstance(require_distinct, bool):
            raise RoleMapError("CONFIG_INVALID", "require_distinct must be a boolean")
        return cls(dict(roles), require_distinct=require_distinct)

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        # no sort_keys: to_dict() emits roles in canonical order (planner first), which reads best and is deterministic
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RoleModelMap":
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            if isinstance(exc, RoleMapError):
                raise
            raise RoleMapError("CONFIG_INVALID", f"cannot read role map {str(path)!r}", cause=str(exc)) from exc


def main() -> int:
    """Self-check with an in-memory provider; prints the pass token."""
    from apex.providers.base import MockProvider

    registry = ProviderRegistry()
    registry.register(MockProvider("local"))
    roles = RoleModelMap({"planner": ("local", "mock-large"), "coder": ("local", "mock-small")})
    reply = roles.generate("coder", [ChatMessage("user", "hello")], registry)
    ok = (reply.model == "mock-small" and roles.route("planner").model == "mock-large"
          and roles.missing_roles() == [Role.REVIEWER, Role.RESEARCHER, Role.VERIFIER])
    try:
        roles.assign("reviewer", "local", "mock-small")
        ok = False  # a duplicate specialist must be refused
    except RoleMapError as exc:
        ok = ok and exc.code == "MODEL_NOT_DISTINCT"
    print("APEX024_ROLE_MAP_OK" if ok else "APEX024_ROLE_MAP_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
