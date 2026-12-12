"""Offline executable qualification checks for the Whisper APEX alpha."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import AgentState, ApexError, ChatMessage, GenerationResponse, ProviderCapabilities, RiskLevel
from apex.providers.base import MockProvider, ProviderRegistry
from apex.providers.router import NoEligibleProviderError, ProviderRouter, RouteCandidate, RouteRequest
from apex.providers.secrets import fingerprint_secret, mask_secret
from apex.runtime.budgets import BudgetExceededError, BudgetLimits, ResourceBudget
from apex.runtime.lifecycle import AgentLifecycleStore, InvalidTransitionError
from apex.runtime.recovery import RecoveryPolicy, run_with_recovery
from apex.tools.cmd_policy import CommandBlocked, classify, gate
from apex.tools.desktop_base import Rect


def test_release_sources_parse_and_required_components_are_present():
    required = (
        "contracts.py", "runtime/lifecycle.py", "runtime/recovery.py",
        "runtime/budgets.py", "providers/base.py", "providers/router.py",
        "tools/cmd_policy.py",
    )
    for relative in required:
        path = ROOT / "apex" / relative
        assert path.is_file() and path.stat().st_size > 0, f"missing release component: {path}"
    sources = sorted((ROOT / "apex").rglob("*.py"))
    assert sources, "the APEX package contains no Python source files"
    for path in sources:
        if "__pycache__" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_shared_contracts_keep_stable_values_and_response_shape():
    assert AgentState.READY.value == "READY"
    assert AgentState.COMPLETED.value == "COMPLETED"
    assert RiskLevel.CRITICAL.value == "CRITICAL"
    response = GenerationResponse(content="qualified", model="mock-small", provider="offline",
                                  prompt_tokens=4, completion_tokens=2)
    assert (response.content, response.model, response.provider) == (
        "qualified", "mock-small", "offline")
    assert response.prompt_tokens + response.completion_tokens == 6


def test_lifecycle_persists_transition_history_in_memory():
    with AgentLifecycleStore(":memory:") as store:
        record = store.create_agent("release-qualification", {"release": "alpha"})
        store.mark_ready(record.agent_id)
        store.start_planning(record.agent_id)
        store.start_execution(record.agent_id)
        done = store.complete(record.agent_id, "offline release smoke")
        assert done.state is AgentState.COMPLETED and done.metadata == {"release": "alpha"}
        assert [step.to_state for step in store.history(record.agent_id)] == [
            AgentState.CREATED, AgentState.READY, AgentState.PLANNING,
            AgentState.EXECUTING, AgentState.COMPLETED,
        ]


def test_lifecycle_rejects_illegal_transition_without_state_drift():
    with AgentLifecycleStore(":memory:") as store:
        record = store.create_agent("invalid-transition-check")
        before = store.get_agent(record.agent_id)
        with pytest.raises(InvalidTransitionError):
            store.start_execution(record.agent_id)
        after = store.get_agent(record.agent_id)
        assert after.state is AgentState.CREATED and after.version == before.version
        assert len(store.history(record.agent_id)) == 1


def test_provider_registry_and_two_local_adapters_generate_and_stream():
    registry = ProviderRegistry()
    first, second = MockProvider("release-a"), MockProvider("release-b")
    registry.register(first)
    registry.register(second)
    prompt = [ChatMessage(role="user", content="alpha qualification")]
    for provider in (first, second):
        answer = provider.generate("mock-small", prompt)
        assert answer.provider == provider.name
        assert "alpha qualification" in answer.content
        assert "alpha qualification" in "".join(provider.stream("mock-small", prompt))
    assert set(registry.list_providers()) == {"release-a", "release-b"}
    assert len(registry.list_models()) == 4


def test_router_enforces_local_privacy_tools_and_context_constraints():
    local = RouteCandidate("local", "local-model", ProviderCapabilities(
        context_length=4096, supports_tools=True, is_local=True))
    cloud = RouteCandidate("cloud", "cloud-model", ProviderCapabilities(
        context_length=32768, supports_tools=True, is_local=False))
    router = ProviderRouter([cloud, local])
    decision = router.route(RouteRequest(needs_tools=True, min_context=2048,
                                         data_class="private", privacy_policy="local_only"))
    assert decision.chosen.provider == "local"
    assert [(item.provider, item.reasons) for item in decision.rejected] == [
        ("cloud", ("privacy policy local_only forbids cloud providers",))]
    incapable = RouteCandidate("no-tools", "tiny", ProviderCapabilities(
        context_length=128, supports_tools=False, is_local=True))
    with pytest.raises(NoEligibleProviderError):
        ProviderRouter([incapable]).route(RouteRequest(needs_tools=True, min_context=1024))


def test_budget_records_real_usage_and_blocks_over_limit_requests():
    budget = ResourceBudget(BudgetLimits(max_tokens=40, max_tool_calls=1))
    budget.reserve_tool_call("lookup")
    budget.charge_tokens(24, 8)
    with pytest.raises(BudgetExceededError) as tool_error:
        budget.reserve_tool_call("lookup")
    assert tool_error.value.resource == "tool_calls"
    with pytest.raises(BudgetExceededError) as token_error:
        budget.ensure_can(completion_tokens=9)
    assert token_error.value.resource == "tokens"
    usage = budget.usage()
    assert usage.total_tokens == 32
    assert usage.tool_calls == 1 and usage.per_tool_calls == {"lookup": 1}


def test_recovery_retries_transient_failure_then_returns_success():
    calls = 0

    def flaky_operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ApexError("TEMPORARY", "retry once", recoverable=True)
        return "healthy"

    assert run_with_recovery(flaky_operation, policy=RecoveryPolicy(max_retries=2)) == "healthy"
    assert calls == 2


def test_command_policy_blocks_destructive_action_before_runner_call():
    invoked: list[str] = []

    def runner(command: str) -> str:
        invoked.append(command)
        return "executed"

    decision = classify("rm -rf /")
    assert decision.risk is RiskLevel.CRITICAL and decision.allowed is False
    with pytest.raises(CommandBlocked):
        gate("rm -rf /", runner)
    assert invoked == []
    assert gate("git status", runner) == "executed"
    assert invoked == ["git status"]


def test_secret_display_helpers_never_expose_full_secret():
    secret = "sk-release-qualification-1234"
    masked = mask_secret(secret)
    assert secret not in masked
    assert masked.endswith("1234 (sha256:" + fingerprint_secret(secret) + ")")
    assert len(fingerprint_secret(secret)) == 12


def test_desktop_geometry_contract_handles_bounds_and_intersections():
    window = Rect(10, 20, 110, 120)
    assert window.width == 100 and window.height == 100
    assert window.contains(10, 20) and not window.contains(110, 120)
    assert window.intersect(Rect(100, 100, 130, 130)) == Rect(100, 100, 110, 120)
    assert window.intersect(Rect(150, 150, 160, 160)) is None


def test_agent_loop_completes_a_real_tool_exchange():
    from apex.runtime.loop import AgentLoop

    class EchoAgent:
        def reason(self, context: str) -> str:
            if context.startswith("Task:"):
                return 'TOOL:echo|ARGS:{"text": "release-ok"}'
            return "complete"

        def execute_tool(self, name: str, args: dict) -> str:
            assert name == "echo"
            return args["text"]

        def is_task_complete(self, observation: str) -> bool:
            return observation == "release-ok"

    context: list[str] = []
    result = AgentLoop(EchoAgent(), context).run("qualify alpha")
    assert result is context and "Observation: release-ok" in context


class ReleaseQualificationUnittest(unittest.TestCase):
    """Expose the exact same checks to runner_cli's unittest discovery mode."""

    def test_sources_and_components(self):
        test_release_sources_parse_and_required_components_are_present()

    def test_contracts(self):
        test_shared_contracts_keep_stable_values_and_response_shape()

    def test_lifecycle_happy_path(self):
        test_lifecycle_persists_transition_history_in_memory()

    def test_lifecycle_rejects_invalid_transition(self):
        test_lifecycle_rejects_illegal_transition_without_state_drift()

    def test_provider_generation_and_registry(self):
        test_provider_registry_and_two_local_adapters_generate_and_stream()

    def test_router_constraints(self):
        test_router_enforces_local_privacy_tools_and_context_constraints()

    def test_resource_budgets(self):
        test_budget_records_real_usage_and_blocks_over_limit_requests()

    def test_recovery(self):
        test_recovery_retries_transient_failure_then_returns_success()

    def test_command_safety(self):
        test_command_policy_blocks_destructive_action_before_runner_call()

    def test_secret_masking(self):
        test_secret_display_helpers_never_expose_full_secret()

    def test_desktop_geometry(self):
        test_desktop_geometry_contract_handles_bounds_and_intersections()

    def test_agent_tool_loop(self):
        test_agent_loop_completes_a_real_tool_exchange()


def main() -> int:
    """Run the qualification suite directly for runner_cli smoke receipts."""
    result = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())])
    if result == pytest.ExitCode.OK:
        print("APEX175_FINAL_RELEASE_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
