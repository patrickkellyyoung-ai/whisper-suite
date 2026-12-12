"""APEX-091: read-only planning specialist agent.

Produces DAG plans with explicit acceptance tests per task, and enforces
read-only tool permissions: the planner may inspect (read/list/glob/grep)
but every write-class tool is denied by default denylist — even if a
caller tries to allowlist it. Plans come from either a model provider
(JSON response, strictly validated) or a deterministic offline heuristic
decomposition when no provider is configured. Every plan is validated
before use: unique ids, known dependencies, non-empty acceptance tests,
acyclic layers via ``TaskDag``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from apex.contracts import ApexError, ChatMessage, ModelProvider
from apex.planning.dag import CycleError, TaskDag

READ_ONLY_TOOLS = frozenset({
    "read_file", "list_dir", "glob", "grep", "search_code", "inspect",
    "read", "ls", "cat", "stat", "head", "tail",
})
WRITE_TOOLS = frozenset({
    "write_file", "edit_file", "apply_patch", "delete_file", "move_file",
    "shell_exec", "run_command", "terminal", "rm", "write", "create_file",
    "modify", "execute",
})


class ReadOnlyViolation(ApexError):
    def __init__(self, tool: str, reason: str = ""):
        super().__init__(code="READ_ONLY_VIOLATION",
                         message=f"planner is read-only: tool {tool!r} denied {reason}".strip(),
                         cause=reason)
        self.tool = tool


class PlanValidationError(ApexError):
    def __init__(self, problems: list[str]):
        super().__init__(code="PLAN_INVALID",
                         message="invalid plan: " + "; ".join(problems))
        self.problems = list(problems)


@dataclass
class PlanTask:
    task_id: str
    title: str
    description: str = ""
    dependencies: list[str] = field(default_factory=list)
    acceptance_tests: list[str] = field(default_factory=list)
    tool_hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class Plan:
    goal: str
    tasks: list[PlanTask]
    layers: list[list[str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"goal": self.goal, "tasks": [t.to_dict() for t in self.tasks],
                "layers": self.layers}


def validate_plan(plan: Plan) -> list[str]:
    """All structural problems with a plan (empty = valid)."""
    problems: list[str] = []
    if not plan.tasks:
        return ["plan has no tasks"]
    ids = [t.task_id for t in plan.tasks]
    if len(set(ids)) != len(ids):
        problems.append(f"duplicate task ids: {sorted(i for i in ids if ids.count(i) > 1)}")
    known = set(ids)
    for t in plan.tasks:
        if not t.task_id.strip():
            problems.append("task with empty id")
        if not t.title.strip():
            problems.append(f"task {t.task_id!r} has empty title")
        if not t.acceptance_tests or not any(a.strip() for a in t.acceptance_tests):
            problems.append(f"task {t.task_id!r} has no explicit acceptance test")
        for dep in t.dependencies:
            if dep not in known:
                problems.append(f"task {t.task_id!r} depends on unknown task {dep!r}")
    if not problems:
        dag = TaskDag()
        for t in plan.tasks:
            dag.add_task(t.task_id)
        try:
            for t in plan.tasks:
                for dep in t.dependencies:
                    dag.add_dependency(dep, t.task_id)
            plan.layers = dag.layers()
        except CycleError as exc:
            problems.append(f"dependency cycle: {' -> '.join(exc.nodes)}")
    return problems


class SpecialistPlanner:
    """Read-only planner: provider-backed or heuristic, always validated."""

    def __init__(self, provider: ModelProvider | None = None, model: str = "planner-model",
                 extra_read_tools: frozenset[str] = frozenset()):
        self.provider = provider
        self.model = model
        self._read_tools = READ_ONLY_TOOLS | frozenset(extra_read_tools)
        self._handlers: dict[str, Callable[..., Any]] = {}

    # -- permission gate --------------------------------------------------------
    def register_tool(self, name: str, fn: Callable[..., Any]) -> None:
        # Registration alone never grants permission; write tools stay denied.
        self._handlers[name] = fn

    def allowed_tools(self) -> frozenset[str]:
        return frozenset(t for t in self._read_tools if t not in WRITE_TOOLS)

    def execute_tool(self, name: str, args: dict[str, Any] | None = None) -> Any:
        if name in WRITE_TOOLS:
            raise ReadOnlyViolation(name, "(write-class tools are denied for the planner)")
        if name not in self.allowed_tools():
            raise ReadOnlyViolation(name, "(not in the read-only allowlist)")
        fn = self._handlers.get(name)
        if fn is None:
            raise ReadOnlyViolation(name, "(allowed class but no handler registered)")
        return fn(**(args or {}))

    # -- planning -------------------------------------------------------------------
    def plan(self, goal: str, *, context: str = "") -> Plan:
        if not str(goal).strip():
            raise PlanValidationError(["goal must be non-empty"])
        if self.provider is not None:
            plan = self._plan_from_provider(goal, context)
        else:
            plan = self._plan_heuristic(goal)
        problems = validate_plan(plan)
        if problems:
            raise PlanValidationError(problems)
        return plan

    def _plan_from_provider(self, goal: str, context: str) -> Plan:
        prompt = (
            "Produce a task DAG plan as JSON only, shape: "
            '{"tasks": [{"id": str, "title": str, "description": str, '
            '"dependencies": [task ids], "acceptance_tests": [non-empty strings], '
            '"tool_hints": [read-only tool names]}]}. '
            f"Goal: {goal}\nContext: {context}\n"
            "Every task MUST list at least one explicit acceptance test."
        )
        response = self.provider.generate(
            self.model, [ChatMessage("user", prompt)], temperature=0.0, max_tokens=2048)
        try:
            payload = json.loads(response.content)
        except (json.JSONDecodeError, TypeError) as exc:
            raise PlanValidationError([f"provider returned non-JSON plan: {exc}"]) from exc
        raw_tasks = payload.get("tasks") if isinstance(payload, dict) else None
        if not isinstance(raw_tasks, list):
            raise PlanValidationError(["provider plan JSON has no tasks list"])
        tasks = []
        for raw in raw_tasks:
            if not isinstance(raw, dict):
                raise PlanValidationError([f"plan task is not an object: {raw!r}"])
            tasks.append(PlanTask(
                task_id=str(raw.get("id", "")),
                title=str(raw.get("title", "")),
                description=str(raw.get("description", "")),
                dependencies=[str(d) for d in raw.get("dependencies", [])],
                acceptance_tests=[str(a) for a in raw.get("acceptance_tests", [])],
                tool_hints=[str(t) for t in raw.get("tool_hints", [])],
            ))
        return Plan(goal=goal, tasks=tasks)

    def _plan_heuristic(self, goal: str) -> Plan:
        segments = [s.strip(" .\n") for s in re.split(r"\s+then\s+|\s+and\s+then\s+|;\s*", goal) if s.strip()]
        if not segments:
            segments = [goal.strip()]
        tasks = []
        prev = None
        for i, seg in enumerate(segments, 1):
            tid = f"step-{i}"
            tasks.append(PlanTask(
                task_id=tid, title=seg[:80],
                description=f"Complete: {seg}",
                dependencies=[prev] if prev else [],
                acceptance_tests=[f"step completes ({seg[:40]}...) with no errors"],
                tool_hints=["read_file"],
            ))
            prev = tid
        return Plan(goal=goal, tasks=tasks)
