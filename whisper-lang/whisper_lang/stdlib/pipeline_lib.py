"""WHISP-442: ``std.pipeline`` -- ETL stage runner with checkpoints and resume.

A pipeline is an ordered list of named stages.  Each stage is a callable that receives the
shared mutable ``context`` dict; a non-``None`` return value is stored in the context under
the stage name, so later stages read earlier results as ``ctx["extract"]`` etc.

After every successful stage an atomic JSON checkpoint is written (temp file + ``os.replace``),
recording the finished prefix, the JSON-serialisable context and the last failure.  A later
``Pipeline(..., resume=True)`` skips exactly that prefix and continues, so a crash in the
``load`` stage never repeats ``extract``/``transform`` work.

Features:
* per-stage ``retries`` (with optional ``backoff_s`` between attempts) and ``optional`` stages;
* ``stop_after`` for deliberate partial runs (the checkpoint stays resumable);
* signature validation -- resuming into a different or reordered stage list is refused;
* optional hooks ``on_stage_start`` / ``on_stage_end`` / ``on_stage_error``;
* ``dry_run()`` plan inspection, ``load_checkpoint`` / ``save_checkpoint`` helpers,
  and a convenience ``run_pipeline`` function.

All user errors raise ``PipelineError`` carrying ``code``, ``stage`` and a readable message.
No external dependencies.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["Pipeline", "PipelineError", "RunReport", "Stage", "run_pipeline",
           "load_checkpoint", "save_checkpoint", "CHECKPOINT_VERSION"]

CHECKPOINT_VERSION = 1


class PipelineError(RuntimeError):
    """A pipeline definition, checkpoint or stage execution problem."""

    def __init__(self, code: str, message: str, stage: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.stage = stage

    def __str__(self) -> str:
        where = " [stage %s]" % self.stage if self.stage else ""
        return "%s: %s%s" % (self.code, self.message, where)


@dataclass(frozen=True)
class Stage:
    """One named ETL step.

    ``func(ctx) -> Any`` -- non-``None`` results are persisted under ``name`` in the context.
    ``retries`` is the number of extra attempts after the first failure.  ``optional`` stages
    record their error and let the pipeline continue.
    """

    name: str
    func: Callable[[dict], Any]
    retries: int = 0
    optional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PipelineError("invalid_stage", "stage name must be a non-empty string")
        if not callable(self.func):
            raise PipelineError("invalid_stage", "stage function must be callable", self.name)
        if isinstance(self.retries, bool) or not isinstance(self.retries, int) or self.retries < 0:
            raise PipelineError("invalid_stage", "retries must be a non-negative integer", self.name)


@dataclass
class RunReport:
    """Outcome of one ``Pipeline.run`` call."""

    pipeline: str
    executed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    attempts: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.failed and not self.pending

    def summary(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "ok": self.ok,
            "executed": list(self.executed),
            "skipped": list(self.skipped),
            "failed": dict(self.failed),
            "pending": list(self.pending),
            "attempts": dict(self.attempts),
            "timings_s": {name: round(value, 6) for name, value in self.timings.items()},
            "duration_s": round(self.duration_s, 6),
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalise_stage(item: Any) -> Stage:
    if isinstance(item, Stage):
        return item
    if isinstance(item, tuple) and len(item) in (2, 3, 4):
        name, func = item[0], item[1]
        extras = item[2:]
        retries = extras[0] if len(extras) >= 1 else 0
        optional = extras[1] if len(extras) >= 2 else False
        return Stage(name, func, retries, optional)
    raise PipelineError("invalid_stage", "stages must be Stage objects or (name, func[, retries[, optional]]) tuples")


def load_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read a checkpoint file; returns ``None`` when it does not exist."""
    target = Path(path)
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PipelineError("corrupt_checkpoint", "cannot read %s: %s" % (target, exc))
    if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
        raise PipelineError("corrupt_checkpoint", "unsupported checkpoint format in %s" % target)
    for key in ("pipeline", "stages", "completed", "context"):
        if key not in data:
            raise PipelineError("corrupt_checkpoint", "checkpoint %s is missing %r" % (target, key))
    if not isinstance(data["stages"], list) or not isinstance(data["completed"], list) \
            or not isinstance(data["context"], dict):
        raise PipelineError("corrupt_checkpoint", "checkpoint %s has invalid field types" % target)
    return data


def save_checkpoint(path: str | os.PathLike[str], state: dict[str, Any]) -> Path:
    """Write ``state`` atomically (temp file in the same directory, then ``os.replace``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload["version"] = CHECKPOINT_VERSION
    payload["updated_at"] = _utc_now()
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n",
                              encoding="utf-8")
        os.replace(temporary, target)
    except (OSError, TypeError) as exc:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise PipelineError("checkpoint_write", "cannot write %s: %s" % (target, exc))
    return target


class Pipeline:
    """Linear checkpointed ETL runner.  Pass ``checkpoint_path=None`` to keep state in memory."""

    def __init__(self, stages: Iterable[Any], *, name: str = "pipeline",
                 checkpoint_path: str | os.PathLike[str] | None = None,
                 backoff_s: float = 0.0,
                 on_stage_start: Callable[[str], None] | None = None,
                 on_stage_end: Callable[[str, float], None] | None = None,
                 on_stage_error: Callable[[str, BaseException, int], None] | None = None) -> None:
        self.stages = tuple(_normalise_stage(item) for item in stages)
        if not self.stages:
            raise PipelineError("empty_pipeline", "a pipeline needs at least one stage")
        names = [stage.name for stage in self.stages]
        duplicates = {item for item in names if names.count(item) > 1}
        if duplicates:
            raise PipelineError("invalid_stage", "duplicate stage names: %s" % sorted(duplicates))
        if not isinstance(name, str) or not name.strip():
            raise PipelineError("invalid_pipeline", "pipeline name must be a non-empty string")
        if backoff_s < 0:
            raise PipelineError("invalid_pipeline", "backoff_s must not be negative")
        self.name = name
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.backoff_s = float(backoff_s)
        self.on_stage_start = on_stage_start
        self.on_stage_end = on_stage_end
        self.on_stage_error = on_stage_error

    # -- introspection ------------------------------------------------------
    @property
    def stage_names(self) -> tuple[str, ...]:
        return tuple(stage.name for stage in self.stages)

    def dry_run(self, *, resume: bool = False) -> dict[str, Any]:
        """Return the plan without executing anything."""
        state = self._validated_state(resume)
        completed = state["completed"] if state else []
        return {
            "pipeline": self.name,
            "stages": list(self.stage_names),
            "completed": list(completed),
            "pending": [name for name in self.stage_names if name not in completed],
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "resumable": bool(state),
        }

    # -- checkpoint helpers -------------------------------------------------
    def _read_state(self) -> dict[str, Any] | None:
        if self.checkpoint_path is None:
            return getattr(self, "_memory_state", None)
        return load_checkpoint(self.checkpoint_path)

    def _write_state(self, state: dict[str, Any]) -> None:
        if self.checkpoint_path is None:
            self._memory_state = state
        else:
            save_checkpoint(self.checkpoint_path, state)

    def _validated_state(self, resume: bool) -> dict[str, Any] | None:
        if not resume:
            return None
        state = self._read_state()
        if state is None:
            return None
        if state.get("pipeline") != self.name:
            raise PipelineError("checkpoint_mismatch", "checkpoint belongs to pipeline %r, not %r"
                                % (state.get("pipeline"), self.name))
        if list(state["stages"]) != list(self.stage_names):
            raise PipelineError("checkpoint_mismatch",
                                "checkpoint stage list differs from this pipeline")
        completed = list(state["completed"])
        if completed != list(self.stage_names[:len(completed)]):
            raise PipelineError("checkpoint_inconsistent",
                                "completed stages are not a prefix of the pipeline")
        return state

    # -- execution ----------------------------------------------------------
    def run(self, context: dict[str, Any] | None = None, *, resume: bool = False,
            stop_after: int | None = None) -> RunReport:
        """Execute pending stages in order, saving a checkpoint after each success.

        ``context`` seeds a fresh run; when resuming it is merged over the checkpointed
        context.  ``stop_after`` executes at most that many *new* stages.
        """
        if stop_after is not None and (isinstance(stop_after, bool) or not isinstance(stop_after, int)
                                       or stop_after < 0):
            raise PipelineError("invalid_pipeline", "stop_after must be a non-negative integer")
        started = time.perf_counter()
        state = self._validated_state(resume)
        if state is None:
            state = {"pipeline": self.name, "stages": list(self.stage_names),
                     "completed": [], "context": {}, "failed": None}
        else:
            state = dict(state)
            state["failed"] = None
        if context:
            if not isinstance(context, dict):
                raise PipelineError("invalid_pipeline", "context must be a dict")
            state["context"] = {**state["context"], **context}

        report = RunReport(pipeline=self.name)
        completed = list(state["completed"])
        report.skipped = list(completed)
        prefix_intact = True
        for index, stage in enumerate(self.stages):
            if index < len(completed):
                continue
            if stop_after is not None and len(report.executed) >= stop_after:
                break
            report.executed.append(stage.name)
            attempts = 0
            stage_started = time.perf_counter()
            while True:
                attempts += 1
                if self.on_stage_start:
                    self.on_stage_start(stage.name)
                try:
                    result = stage.func(state["context"])
                    break
                except Exception as exc:  # stage failures are data, not crashes
                    if self.on_stage_error:
                        self.on_stage_error(stage.name, exc, attempts)
                    allowed = attempts <= stage.retries
                    if allowed:
                        if self.backoff_s:
                            time.sleep(self.backoff_s)
                        continue
                    message = "%s: %s" % (type(exc).__name__, exc)
                    report.attempts[stage.name] = attempts
                    report.timings[stage.name] = time.perf_counter() - stage_started
                    report.failed[stage.name] = message
                    state["failed"] = {"stage": stage.name, "error": message,
                                       "attempts": attempts, "at": _utc_now()}
                    self._write_state(state)
                    if stage.optional:
                        # The checkpoint prefix stops here; this run still continues.
                        prefix_intact = False
                        break
                    raise PipelineError("stage_failed", message, stage.name) from exc
            if stage.name in report.failed:
                continue
            report.attempts[stage.name] = attempts
            elapsed = time.perf_counter() - stage_started
            report.timings[stage.name] = elapsed
            if self.on_stage_end:
                self.on_stage_end(stage.name, elapsed)
            if result is not None:
                try:
                    json.dumps(result)
                except (TypeError, ValueError) as exc:
                    raise PipelineError("not_serializable",
                                        "stage result cannot be stored in a checkpoint: %s" % exc,
                                        stage.name) from exc
                state["context"][stage.name] = result
            if prefix_intact:
                completed.append(stage.name)
                state["completed"] = list(completed)
                state["failed"] = None
                try:
                    self._write_state(state)
                except PipelineError as failure:
                    raise PipelineError("checkpoint_write",
                                        "%s (stage %s finished but is not persisted)"
                                        % (failure.message, stage.name), stage.name)

        ran = set(report.executed)
        report.pending = [name for name in self.stage_names
                          if name not in completed and name not in ran]
        report.context = dict(state["context"])
        report.duration_s = time.perf_counter() - started
        return report

    def __repr__(self) -> str:
        return "Pipeline(%r, stages=%r)" % (self.name, list(self.stage_names))


def run_pipeline(stages: Iterable[Any], context: dict[str, Any] | None = None, *,
                 name: str = "pipeline", checkpoint_path: str | os.PathLike[str] | None = None,
                 resume: bool = False, stop_after: int | None = None,
                 backoff_s: float = 0.0) -> RunReport:
    """One-shot convenience wrapper around ``Pipeline(...).run(...)``."""
    return Pipeline(stages, name=name, checkpoint_path=checkpoint_path,
                    backoff_s=backoff_s).run(context, resume=resume, stop_after=stop_after)


def main() -> None:
    seen: list[str] = []
    stages = [
        Stage("extract", lambda ctx: [1, 2, 3, 4]),
        Stage("transform", lambda ctx: [n * 10 for n in ctx["extract"]]),
        Stage("load", lambda ctx: seen.extend(ctx["transform"])),
    ]
    report = Pipeline(stages, name="demo").run()
    if not report.ok or seen != [10, 20, 30, 40]:
        raise SystemExit("pipeline self-test failed: %s" % report.summary())
    print("WHISP-442 PIPELINE OK: %s" % ", ".join(report.executed))


if __name__ == "__main__":
    main()
