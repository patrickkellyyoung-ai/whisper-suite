"""APEX-024: each agent role routes to its own configured specialist model.

Real pieces throughout: the project's ``ProviderRegistry``, ``BaseProvider``
subclasses that record every call they receive, the real ``RoutingAudit``
(SQLite) and real JSON files. ``Recorder`` is a genuine ``ModelProvider``
implementation, not a patch of the code under test.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError, ChatMessage, GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.providers.audit_trail import RoutingAudit  # noqa: E402
from apex.providers.base import BaseProvider, ProviderError, ProviderRegistry  # noqa: E402
from apex.providers.role_map import (  # noqa: E402
    ALL_ROLES,
    ModelAssignment,
    Role,
    RoleModelMap,
    RoleMapError,
    RoleRequirement,
)

MSG = [ChatMessage("user", "ship the feature")]


class Recorder(BaseProvider):
    """A provider offering named models; remembers exactly what each call asked for."""

    def __init__(self, name: str, models: dict, *, list_key: str = "id", fail: Optional[Exception] = None) -> None:
        super().__init__(name)
        self.models = models            # model id -> ProviderCapabilities
        self.list_key = list_key
        self.fail = fail
        self.calls: list = []

    def list_models(self) -> list:
        return [{self.list_key: m} for m in self.models]

    def capabilities(self, model: str) -> ProviderCapabilities:
        if model not in self.models:
            raise ProviderError("MODEL_NOT_FOUND", model)
        return self.models[model]

    def generate(self, model, messages, **kw) -> GenerationResponse:
        # keyword names are recorded exactly as passed, so "omitted" is distinguishable from "defaulted"
        self.calls.append({"model": model, "n": len(messages), **kw})
        if self.fail:
            raise self.fail
        return GenerationResponse(content=f"{self.name}:{model}", model=model, provider=self.name)

    def stream(self, model, messages, **kw) -> Iterator[str]:
        self.calls.append({"model": model, "stream": True, **kw})
        for word in (self.name, model):
            yield word


def caps(context: int = 8192, tools: bool = True) -> ProviderCapabilities:
    return ProviderCapabilities(context_length=context, supports_tools=tools)


@pytest.fixture
def stack():
    """Two providers, five distinct specialists, a complete role map and the registry holding them."""
    atlas = Recorder("atlas", {"reasoner-14b": caps(32768, tools=False), "coder-7b": caps(16384),
                               "reviewer-8b": caps(16384, tools=False)})
    ollama = Recorder("ollama", {"deep-research": caps(65536), "verifier-3b": caps(8192)}, list_key="name")
    registry = ProviderRegistry()
    registry.register(atlas)
    registry.register(ollama)
    roles = RoleModelMap()
    roles.assign("planner", "atlas", "reasoner-14b", temperature=0.3)
    roles.assign("coder", "atlas", "coder-7b", temperature=0.1, max_tokens=2048)
    roles.assign("reviewer", "atlas", "reviewer-8b")
    roles.assign("researcher", "ollama", "deep-research", temperature=0.7)
    roles.assign("verifier", "ollama", "verifier-3b", temperature=0.0, max_tokens=512)
    return roles, registry, atlas, ollama


# --- the acceptance: each role routes to its configured specialist -----------------------------

def test_each_role_routes_to_its_own_specialist_model(stack):
    roles, registry, atlas, ollama = stack
    expected = {Role.PLANNER: ("atlas", "reasoner-14b"), Role.CODER: ("atlas", "coder-7b"),
                Role.REVIEWER: ("atlas", "reviewer-8b"), Role.RESEARCHER: ("ollama", "deep-research"),
                Role.VERIFIER: ("ollama", "verifier-3b")}
    assert len(set(expected.values())) == 5  # five distinct specialists
    providers = {"atlas": atlas, "ollama": ollama}
    for role, (prov, model) in expected.items():
        before = {n: len(p.calls) for n, p in providers.items()}
        response = roles.generate(role, MSG, registry)
        assert (response.provider, response.model) == (prov, model), role
        assert response.content == f"{prov}:{model}"
        # exactly one call, on exactly that provider, asking for exactly that model
        for name, p in providers.items():
            assert len(p.calls) == before[name] + (1 if name == prov else 0), (role, name)
        assert providers[prov].calls[-1]["model"] == model
    assert [c["model"] for c in atlas.calls] == ["reasoner-14b", "coder-7b", "reviewer-8b"]
    assert [c["model"] for c in ollama.calls] == ["deep-research", "verifier-3b"]


def test_route_returns_the_configured_assignment_for_every_role_and_spelling(stack):
    roles, *_ = stack
    for role in ALL_ROLES:
        a = roles.route(role)
        assert isinstance(a, ModelAssignment) and a.role is role
        assert roles.route(role.value.upper()) is a and roles.route(f"  {role.value} ") is a
    assert roles.route("coder").to_dict() == {"provider": "atlas", "model": "coder-7b", "temperature": 0.1, "max_tokens": 2048}
    assert roles.is_complete() and roles.missing_roles() == [] and len(roles) == 5
    assert roles.models_in_use() == sorted([("atlas", "reasoner-14b"), ("atlas", "coder-7b"), ("atlas", "reviewer-8b"),
                                            ("ollama", "deep-research"), ("ollama", "verifier-3b")])


def test_streaming_also_routes_to_the_roles_model(stack):
    roles, registry, atlas, ollama = stack
    assert "".join(roles.stream("researcher", MSG, registry)) == "ollamadeep-research"
    assert ollama.calls[-1]["model"] == "deep-research" and ollama.calls[-1]["stream"] is True
    assert ollama.calls[-1]["temperature"] == 0.7
    assert not atlas.calls


# --- distinct specialists ------------------------------------------------------------------------

def test_two_roles_cannot_share_a_specialist(stack):
    roles, *_ = stack
    with pytest.raises(RoleMapError) as exc:
        roles.assign("reviewer", "atlas", "coder-7b")
    assert exc.value.code == "MODEL_NOT_DISTINCT" and "'coder'" in exc.value.message
    assert roles.route("reviewer").model == "reviewer-8b"  # the rejected call changed nothing


def test_same_model_name_on_a_different_provider_is_a_different_model(stack):
    roles, *_ = stack
    roles.assign("reviewer", "ollama", "coder-7b")  # same name as atlas/coder-7b, different provider: allowed
    assert roles.route("reviewer").key == ("ollama", "coder-7b") != roles.route("coder").key


def test_reassigning_a_role_to_its_own_model_is_not_a_conflict_and_replace_works(stack):
    roles, *_ = stack
    roles.assign("coder", "atlas", "coder-7b", temperature=0.5)  # same model, new settings
    assert roles.route("coder").temperature == 0.5
    with pytest.raises(RoleMapError) as exc:
        roles.assign("coder", "atlas", "coder-7b", replace=False)
    assert exc.value.code == "ROLE_ALREADY_ASSIGNED"


def test_distinctness_can_be_switched_off_for_single_model_deployments():
    one = RoleModelMap(require_distinct=False)
    for role in ALL_ROLES:
        one.assign(role, "local", "only-model")
    assert one.is_complete() and one.models_in_use() == [("local", "only-model")]
    assert RoleModelMap.from_dict(one.to_dict()).models_in_use() == [("local", "only-model")]  # the flag round-trips


# --- missing / unknown roles -----------------------------------------------------------------------

def test_unassigned_roles_fail_loudly_instead_of_defaulting(stack):
    roles, registry, atlas, ollama = stack
    roles.unassign("verifier")
    assert roles.missing_roles() == [Role.VERIFIER] and not roles.is_complete() and "verifier" not in roles
    with pytest.raises(RoleMapError) as exc:
        roles.generate("verifier", MSG, registry)
    assert exc.value.code == "ROLE_UNASSIGNED" and "verifier" in exc.value.message
    assert not ollama.calls  # nothing was sent anywhere
    with pytest.raises(RoleMapError) as exc2:
        roles.unassign("verifier")
    assert exc2.value.code == "ROLE_UNASSIGNED"
    empty = RoleModelMap()
    assert empty.missing_roles() == list(ALL_ROLES) and len(empty) == 0


@pytest.mark.parametrize("bad", ["", "boss", "Planner2", None, 3, ["coder"], b"coder"])
def test_unknown_role_names_are_rejected(stack, bad):
    roles, registry, *_ = stack
    for call in (lambda: roles.route(bad), lambda: roles.assign(bad, "atlas", "x-model"),
                 lambda: roles.generate(bad, MSG, registry)):
        with pytest.raises(RoleMapError) as exc:
            call()
        assert exc.value.code == "ROLE_UNKNOWN"
    assert bad not in roles
    assert isinstance(exc.value, ApexError)  # integrates with the project-wide error contract


# --- assignment validation ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider,model", [("", "m"), ("p", ""), ("  ", "m"), ("p", "   "), (None, "m"), ("p", None), (3, "m"), ("p", 7)])
def test_blank_or_non_string_provider_and_model_are_rejected(provider, model):
    with pytest.raises(RoleMapError) as exc:
        RoleModelMap().assign("coder", provider, model)
    assert exc.value.code == "ASSIGNMENT_INVALID"


@pytest.mark.parametrize("kwargs", [{"temperature": -0.1}, {"temperature": 2.01}, {"temperature": True}, {"temperature": "hot"},
                                    {"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": True}, {"max_tokens": 1.5}])
def test_out_of_range_sampling_defaults_are_rejected(kwargs):
    roles = RoleModelMap()
    with pytest.raises(RoleMapError) as exc:
        roles.assign("coder", "p", "m", **kwargs)
    assert exc.value.code == "ASSIGNMENT_INVALID" and len(roles) == 0


def test_whitespace_is_trimmed_from_provider_and_model():
    a = RoleModelMap().assign("coder", " atlas ", "  coder-7b\n")
    assert a.key == ("atlas", "coder-7b")


def test_a_rejected_assign_leaves_the_map_untouched(stack):
    roles, *_ = stack
    snapshot = roles.to_dict()
    for bad in (("coder", "atlas", "reasoner-14b"), ("coder", "", "x"), ("nobody", "a", "b")):
        with pytest.raises(RoleMapError):
            roles.assign(*bad)
    assert roles.to_dict() == snapshot


# --- validation against the live providers ---------------------------------------------------------------

def test_a_correct_map_validates_clean_and_ensure_valid_passes(stack):
    roles, registry, *_ = stack
    assert roles.validate(registry) == []
    roles.ensure_valid(registry)


def test_validate_reports_every_problem_at_once(stack):
    roles, registry, *_ = stack
    roles.assign("planner", "ghost", "anything")                    # provider not registered
    roles.assign("reviewer", "atlas", "no-such-model")              # model not offered
    roles.assign("coder", "atlas", "reviewer-8b")                   # a no-tools model for a tool-driving role
    roles.unassign("researcher")                                    # missing role
    problems = {(p.role, p.code) for p in roles.validate(registry)}
    assert problems == {(Role.PLANNER, "PROVIDER_NOT_REGISTERED"), (Role.REVIEWER, "MODEL_NOT_OFFERED"),
                        (Role.CODER, "CAPABILITY_SHORTFALL"), (Role.RESEARCHER, "ROLE_UNASSIGNED")}
    with pytest.raises(RoleMapError) as exc:
        roles.ensure_valid(registry)
    assert exc.value.code == "ROLE_MAP_INVALID" and "ghost" in exc.value.cause and "no-such-model" in exc.value.cause
    assert [p.code for p in roles.validate(registry, require_complete=False)].count("ROLE_UNASSIGNED") == 0


def test_context_window_requirements_are_enforced_and_overridable(stack):
    roles, registry, atlas, _ = stack
    tight = {"verifier": RoleRequirement(min_context=16384, needs_tools=True)}  # verifier-3b has 8192
    shortfalls = [p for p in roles.validate(registry, requirements=tight) if p.code == "CAPABILITY_SHORTFALL"]
    assert [(p.role, "context 8192" in p.message) for p in shortfalls] == [(Role.VERIFIER, True)]
    atlas.models["nano-1b"] = caps(8192, tools=False)  # a free (distinct) model without tool support
    roles.assign("coder", "atlas", "nano-1b")
    assert [p.code for p in roles.validate(registry)] == ["CAPABILITY_SHORTFALL"]  # default: coder needs tools
    loose = {"coder": RoleRequirement(min_context=1, needs_tools=False)}
    assert roles.validate(registry, requirements=loose) == []                      # the override relaxes it


def test_models_are_found_whether_the_adapter_names_the_field_id_name_or_model():
    for key in ("id", "name", "model"):
        reg = ProviderRegistry()
        reg.register(Recorder("p", {"m1": caps()}, list_key=key))
        roles = RoleModelMap({"coder": ("p", "m1")})
        assert roles.validate(reg, require_complete=False) == [], key


def test_a_provider_that_cannot_list_models_is_reported_not_raised():
    class Down(Recorder):
        def list_models(self):
            raise ConnectionError("server is down")

    reg = ProviderRegistry()
    reg.register(Down("p", {"m": caps()}))
    roles = RoleModelMap({"coder": ("p", "m")})
    assert [p.code for p in roles.validate(reg, require_complete=False)] == ["PROVIDER_UNAVAILABLE"]


def test_routing_to_an_unregistered_provider_or_unoffered_model_fails_before_any_call(stack):
    roles, registry, atlas, ollama = stack
    roles.assign("planner", "ghost", "x")
    with pytest.raises(RoleMapError) as exc:
        roles.generate("planner", MSG, registry)
    assert exc.value.code == "PROVIDER_NOT_REGISTERED"
    roles.assign("planner", "atlas", "not-offered")
    with pytest.raises(RoleMapError) as exc:
        roles.generate("planner", MSG, registry)
    assert exc.value.code == "MODEL_NOT_OFFERED" and "reasoner-14b" in exc.value.cause
    with pytest.raises(RoleMapError):
        list(roles.stream("planner", MSG, registry))
    assert not atlas.calls and not ollama.calls


# --- sampling settings ---------------------------------------------------------------------------------------

def test_role_defaults_are_forwarded_and_unset_ones_are_left_to_the_provider(stack):
    roles, registry, atlas, ollama = stack
    roles.generate("coder", MSG, registry)
    assert atlas.calls[-1]["temperature"] == 0.1 and atlas.calls[-1]["max_tokens"] == 2048
    roles.generate("reviewer", MSG, registry)  # no defaults configured for the reviewer
    assert "temperature" not in atlas.calls[-1] and "max_tokens" not in atlas.calls[-1]
    roles.generate("verifier", MSG, registry)
    assert ollama.calls[-1]["temperature"] == 0.0 and ollama.calls[-1]["max_tokens"] == 512  # zero is a value, not "unset"


def test_per_call_arguments_override_the_roles_defaults_and_tools_pass_through(stack):
    roles, registry, atlas, _ = stack
    tools = [{"name": "run_tests"}]
    roles.generate("coder", MSG, registry, temperature=0.9, max_tokens=64, tools=tools)
    call = atlas.calls[-1]
    assert (call["temperature"], call["max_tokens"], call["tools"]) == (0.9, 64, tools)
    assert roles.route("coder").temperature == 0.1  # the stored default is untouched


# --- audit integration ----------------------------------------------------------------------------------------

def test_routing_decisions_are_recorded_in_the_real_audit_trail(stack, tmp_path):
    roles, registry, *_ = stack
    audit = RoutingAudit(tmp_path / "audit.db")
    roles.generate("planner", MSG, registry, task_id="task-9", audit=audit)
    roles.generate("coder", MSG, registry, task_id="task-9", audit=audit)
    roles.generate("verifier", MSG, registry, task_id="task-10", audit=audit)
    nine = audit.history("task-9")
    audit.close()
    assert [(r["provider"], r["model"], r["reason"]) for r in nine] == [
        ("atlas", "reasoner-14b", "role:planner"), ("atlas", "coder-7b", "role:coder")]
    assert all(r["latency_ms"] >= 0 and r["fallback"] is False for r in nine)
    reader = RoutingAudit(tmp_path / "audit.db")
    assert [r["reason"] for r in reader.history("task-10")] == ["role:verifier"]
    reader.close()


def test_an_audit_without_a_task_id_is_refused_before_calling_the_model(stack, tmp_path):
    roles, registry, atlas, _ = stack
    audit = RoutingAudit(tmp_path / "audit.db")
    for bad in (None, "", "   "):
        with pytest.raises(RoleMapError) as exc:
            roles.generate("coder", MSG, registry, audit=audit, task_id=bad)
        assert exc.value.code == "AUDIT_NEEDS_TASK"
    audit.close()
    assert not atlas.calls


def test_a_failing_provider_propagates_its_error_and_records_nothing(stack, tmp_path):
    roles, registry, atlas, _ = stack
    atlas.fail = ProviderError("TIMEOUT", "model timed out", recoverable=True)
    audit = RoutingAudit(tmp_path / "audit.db")
    with pytest.raises(ProviderError) as exc:
        roles.generate("coder", MSG, registry, task_id="t1", audit=audit)
    assert exc.value.code == "TIMEOUT" and exc.value.recoverable
    assert audit.history("t1") == []
    audit.close()


# --- persistence ----------------------------------------------------------------------------------------------

def test_the_map_round_trips_through_a_json_file(stack, tmp_path):
    roles, registry, *_ = stack
    path = roles.save(tmp_path / "roles.json")
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["version"] == 1 and list(on_disk["roles"]) == [r.value for r in ALL_ROLES]
    loaded = RoleModelMap.load(path)
    assert loaded.to_dict() == roles.to_dict()
    for role in ALL_ROLES:
        assert loaded.route(role) == roles.route(role)
    assert loaded.generate("coder", MSG, registry).model == "coder-7b"  # and it routes after loading


@pytest.mark.parametrize("data,why", [
    ("nope", "object"), ({}, "version"), ({"version": 2, "roles": {}}, "version"),
    ({"version": 1}, "roles"), ({"version": 1, "roles": []}, "roles"),
    ({"version": 1, "roles": {}, "extra": 1}, "unknown config keys"),
    ({"version": 1, "roles": {"boss": {"provider": "a", "model": "b"}}}, "unknown role"),
    ({"version": 1, "roles": {"coder": {"provider": "a", "model": "b", "colour": "red"}}}, "unknown assignment fields"),
    ({"version": 1, "roles": {"coder": {"provider": "a"}}}, "model"),
    ({"version": 1, "require_distinct": "yes", "roles": {}}, "boolean"),
    ({"version": 1, "roles": {"coder": {"provider": "a", "model": "m"}, "planner": {"provider": "a", "model": "m"}}}, "distinct"),
])
def test_malformed_configs_are_rejected_with_a_reason(data, why):
    with pytest.raises(RoleMapError) as exc:
        RoleModelMap.from_dict(data)
    assert why in (exc.value.message + (exc.value.cause or "")).lower() or why in exc.value.message


def test_loading_a_missing_or_corrupt_file_is_a_clean_error(tmp_path):
    with pytest.raises(RoleMapError) as exc:
        RoleModelMap.load(tmp_path / "absent.json")
    assert exc.value.code == "CONFIG_INVALID"
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RoleMapError) as exc:
        RoleModelMap.load(tmp_path / "bad.json")
    assert exc.value.code == "CONFIG_INVALID"


# --- concurrency -----------------------------------------------------------------------------------------------

def test_threads_assigning_distinct_models_all_land():
    roles = RoleModelMap()
    errors: list = []

    def work(role: Role) -> None:
        try:
            roles.assign(role, "p", f"model-for-{role.value}")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(r,)) for r in ALL_ROLES]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and roles.is_complete() and len(roles.models_in_use()) == 5


def test_threads_racing_for_one_model_exactly_one_role_wins():
    roles = RoleModelMap()
    barrier = threading.Barrier(len(ALL_ROLES))
    wins: list = []
    losses: list = []

    def work(role: Role) -> None:
        barrier.wait()
        try:
            roles.assign(role, "p", "the-only-good-model")
            wins.append(role)
        except RoleMapError as exc:
            losses.append(exc.code)

    threads = [threading.Thread(target=work, args=(r,)) for r in ALL_ROLES]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(wins) == 1 and losses == ["MODEL_NOT_DISTINCT"] * 4 and len(roles) == 1


def test_module_self_check_passes():
    from apex.providers import role_map
    assert role_map.main() == 0


if __name__ == "__main__":
    # The sealed runner executes a test *file* as `python file.py -v`, which is not pytest. Without this block
    # that run would collect nothing and pass vacuously; with it, the same command runs every test below.
    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider", *sys.argv[1:]]))
