"""Real evaluator/scorer calls and persistent report evidence; no AI network calls."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from whisper_lang.ai.eval_harness import EvalError, evaluate, evaluate_jsonl, write_report
from whisper_lang.stdlib.jsonl_lib import JsonlError, iter_records, write_records


def test_one_pass_generator_and_analytical_named_metric_means():
    seen = []
    def scorer(row):
        seen.append(row)
        return {"accuracy": row / 2, "inverse": 1 - row / 2}
    report = evaluate((i for i in range(3)), scorer)
    assert seen == [0, 1, 2]
    assert report.successful == 3 and report.failed == 0
    assert report.mean_scores == {"accuracy": 0.5, "inverse": 0.5}
    assert [case.index for case in report.cases] == [0, 1, 2]
    assert all(case.elapsed_s >= 0 for case in report.cases)


def test_actual_ask_runtime_prediction_and_package_eval_api():
    from whisper_lang.ai import eval as ai_eval
    from whisper_lang.ai.ask_runtime import AskRuntime
    calls = []
    def handler(prompt, options):
        calls.append(prompt)
        return prompt.upper()
    runtime = AskRuntime(handler=handler)
    report = ai_eval([{"input": "one", "expected": "ONE"}, {"input": "two", "expected": "wrong"}],
                     lambda response, expected: 1.0 if response.ok and response.text == expected else 0.0,
                     predictor=runtime.ask)
    assert report.mean_scores == {"score": 0.5} and calls == ["one", "two"]
    assert report.cases[0].output.text == "ONE" and report.cases[1].expected == "wrong"


def test_declared_failures_are_recorded_not_counted_as_success_and_unknown_errors_propagate():
    def scorer(row):
        if row == "bad":
            raise LookupError("missing label")
        return 0.75
    report = evaluate(["good", "bad"], scorer, error_types=(LookupError,))
    assert (report.successful, report.failed) == (1, 1) and report.mean_scores == {"score": 0.75}
    assert report.cases[1].error == {"type": "LookupError", "message": "missing label"}
    assert report.cases[1].scores == {}
    all_failed = evaluate(["bad"], scorer, error_types=(LookupError,))
    assert all_failed.failed == 1 and all_failed.mean_scores == {}
    with pytest.raises(LookupError, match="missing label"):
        evaluate(["bad"], scorer)


def test_invalid_scores_metric_shapes_and_limits_fail_explicitly():
    for value in (True, float("nan"), float("inf"), -0.1, 1.1, {}, {"": 1}):
        with pytest.raises(EvalError):
            evaluate([1], lambda _: value)
    with pytest.raises(EvalError, match="same metric"):
        evaluate([1, 2], lambda row: {"a" if row == 1 else "b": 1})
    for dataset in ([], "text", {"input": "x"}):
        with pytest.raises(EvalError):
            evaluate(dataset, lambda _: 1)
    with pytest.raises(EvalError, match="max_cases"):
        evaluate(range(3), lambda _: 1, max_cases=2)
    with pytest.raises(EvalError, match="classified"):
        evaluate([1], lambda _: 1, error_types=(Exception,))
    with pytest.raises(EvalError, match="requires"):
        evaluate([{"input": "x"}], lambda *_: 1, predictor=lambda value: value)


def test_real_jsonl_dataset_and_atomic_report_round_trip(tmp_path):
    source, output = tmp_path / "dataset.jsonl", tmp_path / "report.jsonl"
    write_records(source, [{"input": "a", "expected": "A"}, {"input": "b", "expected": "B"}])
    report = evaluate_jsonl(source, lambda value, expected: float(value == expected), predictor=str.upper)
    assert write_report(output, report) == 3
    records = list(iter_records(output))
    assert records[0] == {"type": "summary", "successful": 2, "failed": 0, "mean_scores": {"score": 1.0}}
    assert [(row["input"], row["output"], row["scores"]) for row in records[1:]] == [
        ("a", "A", {"score": 1.0}), ("b", "B", {"score": 1.0})]
    original = output.read_bytes()
    bad = evaluate([object()], lambda _: 1)
    with pytest.raises(JsonlError):
        write_report(output, bad)
    assert output.read_bytes() == original and not list(tmp_path.glob("*.part"))


def test_malformed_jsonl_and_rollback_clock_are_not_silent(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('1\nnot-json\n', encoding="utf-8")
    with pytest.raises(JsonlError) as error:
        evaluate_jsonl(path, lambda _: 1)
    assert error.value.line_number == 2
    clock = iter([2, 1])
    with pytest.raises(EvalError, match="monotonic"):
        evaluate([1], lambda _: 1, clock=lambda: next(clock))
