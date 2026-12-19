"""Acceptance tests for WHISP-442: ``std.pipeline`` ETL runner with checkpoints and resume."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.pipeline_lib import (  # noqa: E402
    Pipeline,
    PipelineError,
    Stage,
    load_checkpoint,
    run_pipeline,
    save_checkpoint,
)


def test_linear_stages_share_context_and_checkpoint(tmp_path):
    checkpoint = tmp_path / "state" / "etl.json"
    calls = []

    def extract(ctx):
        calls.append("extract")
        assert ctx["seed"] == 5
        return [1, 2, 3, 4]

    def transform(ctx):
        calls.append("transform")
        return [value * 10 for value in ctx["extract"]]

    def load(ctx):
        calls.append("load")
        (tmp_path / "out.txt").write_text(",".join(map(str, ctx["transform"])), encoding="utf-8")

    pipeline = Pipeline([Stage("extract", extract), Stage("transform", transform),
                         ("load", load)], name="sales", checkpoint_path=checkpoint)
    report = pipeline.run({"seed": 5})

    assert report.ok
    assert report.executed == ["extract", "transform", "load"]
    assert report.skipped == [] and report.pending == []
    assert calls == ["extract", "transform", "load"]
    assert report.context["transform"] == [10, 20, 30, 40]
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "10,20,30,40"

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert state["version"] == 1 and state["pipeline"] == "sales"
    assert state["stages"] == ["extract", "transform", "load"]
    assert state["completed"] == ["extract", "transform", "load"]
    assert state["context"]["extract"] == [1, 2, 3, 4]
    assert not (checkpoint.parent / (checkpoint.name + ".tmp")).exists()
    assert report.timings.keys() == {"extract", "transform", "load"}


def test_resume_skips_completed_stages(tmp_path):
    checkpoint = tmp_path / "ck.json"
    calls = []

    def make(name, value):
        def stage(_ctx):
            calls.append(name)
            return value
        return stage

    stages = [Stage("a", make("a", 1)), Stage("b", make("b", 2)), Stage("c", make("c", 3))]
    first = Pipeline(stages, checkpoint_path=checkpoint).run(stop_after=2)
    assert first.executed == ["a", "b"]
    assert first.pending == ["c"]
    assert calls == ["a", "b"]

    calls.clear()
    resumed = Pipeline(stages, checkpoint_path=checkpoint).run(resume=True)
    assert resumed.ok
    assert resumed.skipped == ["a", "b"]
    assert resumed.executed == ["c"]
    assert calls == ["c"]
    assert resumed.context == {"a": 1, "b": 2, "c": 3}


def test_retry_until_success_then_give_up(tmp_path):
    attempts = {"n": 0}

    def flaky(_ctx):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ValueError("transient")
        return "ok"

    report = Pipeline([Stage("flaky", flaky, retries=2)]).run()
    assert report.ok and attempts["n"] == 3
    assert report.attempts["flaky"] == 3

    attempts["n"] = 0
    checkpoint = tmp_path / "failed.json"
    pipeline = Pipeline([Stage("flaky", flaky, retries=1)], checkpoint_path=checkpoint)
    with pytest.raises(PipelineError) as error:
        pipeline.run()
    assert error.value.code == "stage_failed"
    assert error.value.stage == "flaky"
    assert attempts["n"] == 2
    state = load_checkpoint(checkpoint)
    assert state["failed"]["stage"] == "flaky"
    assert state["failed"]["attempts"] == 2
    assert state["completed"] == []


def test_failed_stage_resumes_without_repeating_earlier_work(tmp_path):
    checkpoint = tmp_path / "ck.json"
    counts = {"extract": 0, "load": 0}
    broken = {"on": True}

    def extract(_ctx):
        counts["extract"] += 1
        return ["row1", "row2"]

    def load(ctx):
        counts["load"] += 1
        if broken["on"]:
            raise OSError("disk full")
        return len(ctx["extract"])

    stages = [Stage("extract", extract), Stage("load", load)]
    with pytest.raises(PipelineError):
        Pipeline(stages, checkpoint_path=checkpoint).run()
    assert counts == {"extract": 1, "load": 1}
    assert load_checkpoint(checkpoint)["completed"] == ["extract"]

    broken["on"] = False
    report = Pipeline(stages, checkpoint_path=checkpoint).run(resume=True)
    assert report.ok
    assert report.skipped == ["extract"]
    assert report.executed == ["load"]
    assert counts == {"extract": 1, "load": 2}
    assert report.context["load"] == 2


def test_optional_stage_failure_continues_but_breaks_prefix(tmp_path):
    checkpoint = tmp_path / "ck.json"
    ran = []

    def good(name, value):
        def stage(_ctx):
            ran.append(name)
            return value
        return stage

    def bad(_ctx):
        ran.append("bad")
        raise RuntimeError("no source file")

    stages = [Stage("first", good("first", 1)), Stage("bad", bad, optional=True),
              Stage("last", good("last", 3))]
    report = Pipeline(stages, checkpoint_path=checkpoint).run()
    assert not report.ok
    assert report.failed == {"bad": "RuntimeError: no source file"}
    assert ran == ["first", "bad", "last"]
    assert report.context == {"first": 1, "last": 3}
    state = load_checkpoint(checkpoint)
    assert state["completed"] == ["first"]
    assert state["failed"]["stage"] == "bad"

    ran.clear()
    retried = Pipeline([Stage("first", good("first", 1)), Stage("bad", good("bad", 2)),
                        Stage("last", good("last", 3))],
                       checkpoint_path=checkpoint).run(resume=True)
    assert retried.ok
    assert retried.skipped == ["first"]
    assert retried.executed == ["bad", "last"]
    assert retried.context == {"first": 1, "bad": 2, "last": 3}


def test_retries_are_attempted_for_optional_stages(tmp_path):
    attempts = {"n": 0}

    def eventually(_ctx):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("slow")
        return "recovered"

    report = Pipeline([Stage("eventually", eventually, retries=1, optional=True)],
                      backoff_s=0).run()
    assert report.ok
    assert report.failed == {}
    assert report.context["eventually"] == "recovered"
    assert attempts["n"] == 2


def test_resume_rejects_mismatched_or_corrupt_checkpoints(tmp_path):
    checkpoint = tmp_path / "ck.json"
    base = [Stage("a", lambda _ctx: 1), Stage("b", lambda _ctx: 2)]
    Pipeline(base, name="etl", checkpoint_path=checkpoint).run(stop_after=1)

    other = Pipeline([Stage("b", lambda _ctx: 2), Stage("a", lambda _ctx: 1)],
                     name="etl", checkpoint_path=checkpoint)
    with pytest.raises(PipelineError) as error:
        other.run(resume=True)
    assert error.value.code == "checkpoint_mismatch"

    renamed = Pipeline(base, name="other", checkpoint_path=checkpoint)
    with pytest.raises(PipelineError) as error:
        renamed.run(resume=True)
    assert error.value.code == "checkpoint_mismatch"

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(PipelineError) as error:
        Pipeline(base, checkpoint_path=corrupt).run(resume=True)
    assert error.value.code == "corrupt_checkpoint"

    bad_version = tmp_path / "version.json"
    bad_version.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(PipelineError) as error:
        load_checkpoint(bad_version)
    assert error.value.code == "corrupt_checkpoint"

    inconsistent = tmp_path / "prefix.json"
    save_checkpoint(inconsistent, {"pipeline": "pipeline", "stages": ["a", "b"],
                                   "completed": ["b"], "context": {}})
    with pytest.raises(PipelineError) as error:
        Pipeline(base, checkpoint_path=inconsistent).run(resume=True)
    assert error.value.code == "checkpoint_inconsistent"


def test_checkpoint_requires_json_results(tmp_path):
    pipeline = Pipeline([Stage("weird", lambda _ctx: {1, 2, 3})],
                        checkpoint_path=tmp_path / "ck.json")
    with pytest.raises(PipelineError) as error:
        pipeline.run()
    assert error.value.code == "not_serializable"
    assert error.value.stage == "weird"
    assert not (tmp_path / "ck.json").exists()


def test_dry_run_and_in_memory_state():
    pipeline = Pipeline([Stage("a", lambda _ctx: 1), Stage("b", lambda _ctx: 2)])
    plan = pipeline.dry_run()
    assert plan == {"pipeline": "pipeline", "stages": ["a", "b"], "completed": [],
                    "pending": ["a", "b"], "checkpoint": None, "resumable": False}
    pipeline.run(stop_after=1)
    resumed_plan = pipeline.dry_run(resume=True)
    assert resumed_plan["completed"] == ["a"]
    assert resumed_plan["pending"] == ["b"]
    assert resumed_plan["resumable"] is True
    assert pipeline.run(resume=True).executed == ["b"]


def test_hooks_report_stage_lifecycle():
    events = []

    def boom(_ctx):
        raise ValueError("bad stage")

    pipeline = Pipeline([Stage("ok", lambda _ctx: 1), Stage("boom", boom, retries=1)],
                        on_stage_start=lambda name: events.append(("start", name)),
                        on_stage_end=lambda name, seconds: events.append(("end", name, seconds >= 0)),
                        on_stage_error=lambda name, exc, attempt: events.append(("error", name, attempt)))
    with pytest.raises(PipelineError):
        pipeline.run()
    assert events == [("start", "ok"), ("end", "ok", True),
                      ("start", "boom"), ("error", "boom", 1),
                      ("start", "boom"), ("error", "boom", 2)]


def test_validation_errors():
    with pytest.raises(PipelineError) as error:
        Pipeline([])
    assert error.value.code == "empty_pipeline"
    with pytest.raises(PipelineError) as error:
        Pipeline([Stage("a", lambda _ctx: 1), Stage("a", lambda _ctx: 2)])
    assert error.value.code == "invalid_stage"
    with pytest.raises(PipelineError):
        Stage("", lambda _ctx: 1)
    with pytest.raises(PipelineError):
        Stage("x", 3)
    with pytest.raises(PipelineError):
        Stage("x", lambda _ctx: 1, retries=-1)
    with pytest.raises(PipelineError):
        Pipeline([("x", lambda _ctx: 1, 1, True, "extra")])
    pipeline = Pipeline([Stage("a", lambda _ctx: 1)])
    with pytest.raises(PipelineError):
        pipeline.run(stop_after=-1)
    with pytest.raises(PipelineError):
        Pipeline([("a", lambda _ctx: 1)], name="")
    with pytest.raises(PipelineError):
        Pipeline([("a", lambda _ctx: 1)], backoff_s=-1)


def test_run_pipeline_helper_executes(tmp_path):
    seen = []
    report = run_pipeline([("fill", lambda _ctx: [1, 2]),
                           ("consume", lambda ctx: seen.extend(ctx["fill"]))],
                          name="helper", checkpoint_path=tmp_path / "helper.json")
    assert report.ok and seen == [1, 2]
    assert report.executed == ["fill", "consume"]


def main() -> None:
    import inspect
    import tempfile
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for check in checks:
        if inspect.signature(check).parameters:
            with tempfile.TemporaryDirectory() as folder:
                check(Path(folder))
        else:
            check()
    print("WHISP-442 PIPELINE TESTS PASSED (%d tests)" % len(checks))


if __name__ == "__main__":
    main()
