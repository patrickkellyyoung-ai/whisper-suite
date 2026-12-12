"""APEX-091 acceptance: read-only permissions enforced; plan output valid."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.planning.specialist_planner import (  # noqa: E402
    PlanValidationError,
    ReadOnlyViolation,
    SpecialistPlanner,
    validate_plan,
)


class FakeProvider:
    name = "fake-planner"

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def list_models(self):
        return [{"id": "planner-model"}]

    def capabilities(self, model):
        return ProviderCapabilities()

    def generate(self, model, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        self.calls.append(messages)
        content = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        return GenerationResponse(content=content, model=model, provider=self.name)

    def stream(self, model, messages, **kw):
        yield ""


GOOD_PLAN = {"tasks": [
    {"id": "fetch", "title": "Fetch data", "description": "download source",
     "dependencies": [], "acceptance_tests": ["file exists and non-empty"], "tool_hints": ["read_file"]},
    {"id": "parse", "title": "Parse data", "description": "parse records",
     "dependencies": ["fetch"], "acceptance_tests": ["parser outputs 10 records"], "tool_hints": ["read_file"]},
    {"id": "report", "title": "Write report", "description": "summarize",
     "dependencies": ["parse"], "acceptance_tests": ["report.txt contains totals"], "tool_hints": ["read_file"]},
]}


def test_provider_plan_validated_with_layers():
    planner = SpecialistPlanner(provider=FakeProvider(GOOD_PLAN))
    plan = planner.plan("build a data pipeline")
    assert [t.task_id for t in plan.tasks] == ["fetch", "parse", "report"]
    assert plan.layers == [["fetch"], ["parse"], ["report"]]
    assert all(t.acceptance_tests for t in plan.tasks)
    assert plan.to_dict()["layers"] == plan.layers


def test_invalid_provider_outputs_rejected():
    with pytest.raises(PlanValidationError):
        SpecialistPlanner(provider=FakeProvider("not json at all")).plan("goal x")
    cyclic = {"tasks": [
        {"id": "a", "title": "A", "dependencies": ["b"], "acceptance_tests": ["ok"]},
        {"id": "b", "title": "B", "dependencies": ["a"], "acceptance_tests": ["ok"]},
    ]}
    with pytest.raises(PlanValidationError) as ei:
        SpecialistPlanner(provider=FakeProvider(cyclic)).plan("goal x")
    assert any("cycle" in p for p in ei.value.problems)
    no_acceptance = {"tasks": [{"id": "a", "title": "A", "dependencies": [],
                                "acceptance_tests": []}]}
    with pytest.raises(PlanValidationError) as ei2:
        SpecialistPlanner(provider=FakeProvider(no_acceptance)).plan("goal x")
    assert any("acceptance" in p for p in ei2.value.problems)


def test_heuristic_offline_plan_valid():
    planner = SpecialistPlanner()
    plan = planner.plan("fetch the data then parse it and then index the results")
    assert len(plan.tasks) >= 2
    assert plan.layers[0] and len(plan.layers) == len(plan.tasks)  # sequential chain
    assert validate_plan(plan) == []
    assert all(t.acceptance_tests for t in plan.tasks)


def test_read_only_tool_gate():
    planner = SpecialistPlanner()
    planner.register_tool("read_file", lambda path="": f"contents of {path}")
    planner.register_tool("write_file", lambda path="", content="": "wrote")
    planner.register_tool("shell_exec", lambda command="": "ran")
    assert planner.execute_tool("read_file", {"path": "x.py"}) == "contents of x.py"
    for tool in ("write_file", "shell_exec", "delete_file", "run_command"):
        with pytest.raises(ReadOnlyViolation):
            planner.execute_tool(tool, {})
    with pytest.raises(ReadOnlyViolation):
        planner.execute_tool("unknown_tool", {})


def test_write_tool_denied_even_if_allowlisted():
    planner = SpecialistPlanner(extra_read_tools=frozenset({"write_file"}))
    assert "write_file" not in planner.allowed_tools()  # denylist wins
    with pytest.raises(ReadOnlyViolation):
        planner.execute_tool("write_file", {})


def test_empty_goal_rejected():
    with pytest.raises(PlanValidationError):
        SpecialistPlanner().plan("   ")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: read-only enforced; plans validated (DAG, acceptance tests, provider JSON)")
        print("APEX-091 PASS: planner specialist agent")
    raise SystemExit(rc)
