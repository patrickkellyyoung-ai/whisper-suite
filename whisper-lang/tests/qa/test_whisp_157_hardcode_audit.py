"""Altered-input hardcoded-output detector (WHISP-157).

A callable is audited by running it on distinct inputs. If every output is
identical, the result is a hardcode finding. A function whose output
actually changes is clean. One input is not enough to judge.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass


class AuditError(ValueError):
    pass


@dataclass
class Finding:
    hardcoded: bool
    inputs: list
    outputs: list
    reason: str


def audit(fn, inputs: list) -> Finding:
    if not callable(fn):
        raise AuditError("fn must be callable")
    if not isinstance(inputs, list) or len(inputs) < 2:
        raise AuditError("at least two inputs are required")
    if len({repr(item) for item in inputs}) < 2:
        raise AuditError("inputs must differ")
    outputs = []
    for item in inputs:
        try:
            outputs.append(fn(item))
        except Exception as exc:
            raise AuditError(f"callable failed on {item!r}: {exc}") from exc
    same = len({repr(item) for item in outputs}) == 1
    if same:
        return Finding(True, list(inputs), outputs, "output did not change when the input changed")
    return Finding(False, list(inputs), outputs, "output tracked the input")


def _constant(value):
    return 42


def _double(value):
    return value * 2


def _render(record: dict) -> str:
    return f"{record['name']}={record['qty']}"


def _frozen(_record: dict) -> str:
    return "name=1"


def run_audit() -> None:
    constant = audit(_constant, [1, 2, 9])
    assert constant.hardcoded is True
    assert constant.outputs == [42, 42, 42]
    live = audit(_double, [1, 2, 9])
    assert live.hardcoded is False
    assert live.outputs == [2, 4, 18]
    frozen = audit(_frozen, [{"name": "bolt", "qty": 1}, {"name": "nut", "qty": 4}])
    assert frozen.hardcoded is True
    rendered = audit(_render, [{"name": "bolt", "qty": 1}, {"name": "nut", "qty": 4}])
    assert rendered.hardcoded is False
    assert rendered.outputs == ["bolt=1", "nut=4"]
    try:
        audit(_double, [1])
        raise AssertionError("one input must fail")
    except AuditError as exc:
        assert "two" in str(exc)
    try:
        audit(_double, [3, 3])
        raise AssertionError("identical inputs must fail")
    except AuditError as exc:
        assert "differ" in str(exc)
    print("WHISP_157_OK")


def test_constant_function_is_flagged():
    finding = audit(lambda value: "ok", ["a", "b", "c"])
    assert finding.hardcoded is True
    assert finding.outputs == ["ok", "ok", "ok"]
    assert "did not change" in finding.reason


def test_input_sensitive_function_is_clean():
    finding = audit(lambda value: value + "!", ["a", "b"])
    assert finding.hardcoded is False
    assert finding.outputs == ["a!", "b!"]


def test_record_renderer_tracks_fields_and_rejects_thin_cases():
    finding = audit(_render, [{"name": "bolt", "qty": 2}, {"name": "washer", "qty": 5}])
    assert finding.hardcoded is False
    assert finding.outputs[0] != finding.outputs[1]
    try:
        audit(_double, [4, 4])
        raise AssertionError("identical inputs must fail")
    except AuditError as exc:
        assert "differ" in str(exc)
    try:
        audit("not-a-function", [1, 2])
        raise AssertionError("a non-callable must fail")
    except AuditError as exc:
        assert "callable" in str(exc)


def main() -> int:
    run_audit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
