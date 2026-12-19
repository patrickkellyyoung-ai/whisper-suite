"""Structured JSON test output format for Agora smoke/mint/check (WHISP2-099).

Whisper Lang v2.0 Pillar 3: standardises the three Agora receipt-runner stages
into one stable, machine-readable schema (``wh.agora.report.v1``):

  * ``build_smoke_report(raw_runner_smoke_json)`` — canonical smoke report from
    the Agora ``runner_cli smoke`` JSON (deliverable digest, token check,
    returncode/timing, output digest/tail, parsed pytest/unittest test records
    and summary counts),
  * ``build_mint_report(...)`` — canonical mint stage (ticket, run_id,
    deliverable sha256, passed/sealed flags, optional signature/receipt),
  * ``build_check_report(...)`` — canonical enforce-gate check stage (allowed,
    mode, reason, receipt, token cross-check),
  * ``parse_pytest_output`` / ``parse_unittest_output`` / ``parse_test_output``
    — parse verbose test logs into ``{name, status, ok, skipped}`` records,
  * ``validate_report(report)`` — schema/consistency validation returning a
    list of human-readable errors (empty when valid),
  * ``merge_chain(smoke, mint, check)`` — combined receipt-chain report
    (``wh.agora.chain.v1``) verifying ticket/run_id consistency and that every
    stage passed/allowed/sealed.

CLI:
    python wh_json_report.py smoke <runner_smoke.json> [--ticket T] [--agent A]
                                   [--out FILE]
    python wh_json_report.py chain <smoke.json> <mint.json> <check.json> [--out FILE]
    python wh_json_report.py            # no args: run bundled tests

Exit codes: 0 ok, 1 chain not ok, 2 input/validation error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

PASS_TOKEN = "WHISP2_099_OK"
SCHEMA_VERSION = "wh.agora.report.v1"
CHAIN_SCHEMA = "wh.agora.chain.v1"
KINDS = ("smoke", "mint", "check")
TEST_STATUSES = ("passed", "failed", "skipped", "error")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class JsonReportError(ValueError):
    """Raised for malformed input or when building an invalid report."""


# ---- helpers -----------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _require_nonempty_str(v: Any, name: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise JsonReportError(f"{name} must be a non-empty string")
    return v


# ---- test output parsers -------------------------------------------------------

_PYTEST_LINE_RE = re.compile(
    r"^(\S+::\S+)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b")
_PYTEST_SHORT_RE = re.compile(r"^(FAILED|ERROR)\s+(\S+)")
_UNITTEST_LINE_RE = re.compile(
    r"^(\S+)\s+\(([^)]+)\)\s+\.\.\.\s+(ok|FAIL|ERROR|skipped.*)$")
_PYTEST_STATUS = {
    "PASSED": "passed", "FAILED": "failed", "SKIPPED": "skipped",
    "ERROR": "error", "XFAIL": "skipped", "XPASS": "passed",
}


def _record(name: str, status: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "ok": status == "passed",
        "skipped": status == "skipped",
    }


def parse_pytest_output(text: str) -> list[dict[str, Any]]:
    """Parse verbose pytest output lines into structured test records."""
    if not isinstance(text, str):
        raise JsonReportError("test output must be a string")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m = _PYTEST_LINE_RE.match(line)
        if m:
            name, status = m.group(1), _PYTEST_STATUS[m.group(2)]
            if name not in seen:
                seen.add(name)
                records.append(_record(name, status))
            continue
        m2 = _PYTEST_SHORT_RE.match(line)
        if m2:
            status = "failed" if m2.group(1) == "FAILED" else "error"
            name = m2.group(2)
            if name not in seen:
                seen.add(name)
                records.append(_record(name, status))
    return records


def parse_unittest_output(text: str) -> list[dict[str, Any]]:
    """Parse verbose unittest output lines into structured test records."""
    if not isinstance(text, str):
        raise JsonReportError("test output must be a string")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        m = _UNITTEST_LINE_RE.match(raw_line.strip())
        if not m:
            continue
        method, where, outcome = m.group(1), m.group(2), m.group(3)
        name = f"{where}.{method}"
        if outcome == "ok":
            status = "passed"
        elif outcome == "FAIL":
            status = "failed"
        elif outcome == "ERROR":
            status = "error"
        else:
            status = "skipped"
        if name not in seen:
            seen.add(name)
            records.append(_record(name, status))
    return records


def parse_test_output(text: str) -> list[dict[str, Any]]:
    """Parse pytest or unittest verbose output (auto-detected, deduplicated)."""
    records = parse_pytest_output(text)
    seen = {r["name"] for r in records}
    for rec in parse_unittest_output(text):
        if rec["name"] not in seen:
            seen.add(rec["name"])
            records.append(rec)
    return records


def summarize_tests(tests: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "errored": 0}
    for t in tests:
        counts["total"] += 1
        status = t.get("status")
        if status == "passed":
            counts["passed"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif status == "skipped":
            counts["skipped"] += 1
        elif status == "error":
            counts["errored"] += 1
    return counts


# ---- report builders -----------------------------------------------------------

def build_smoke_report(raw: Mapping[str, Any], *, ticket: Optional[str] = None,
                       agent: Optional[str] = None) -> dict[str, Any]:
    """Convert an Agora runner_cli smoke JSON dict into the canonical report."""
    if not isinstance(raw, Mapping):
        raise JsonReportError("raw smoke input must be a mapping")
    run_id = _require_nonempty_str(raw.get("run_id"), "run_id")
    passed = raw.get("passed")
    if not isinstance(passed, bool):
        raise JsonReportError("passed must be a boolean")
    deliverable_path = raw.get("deliverable")
    if not isinstance(deliverable_path, str) or not deliverable_path.strip():
        raise JsonReportError("deliverable path is required")
    info = raw.get("deliverable_info") if isinstance(raw.get("deliverable_info"), Mapping) else {}
    output = raw.get("output", "")
    if not isinstance(output, str):
        raise JsonReportError("output must be a string")
    tail = raw.get("output_tail")
    if not isinstance(tail, str):
        tail = output[-2000:]
    returncode = raw.get("returncode", 0 if passed else 1)
    if not _is_int(returncode):
        raise JsonReportError("returncode must be an integer")
    duration = raw.get("duration_s", raw.get("duration", 0.0))
    if not _is_num(duration) or not math.isfinite(float(duration)) or float(duration) < 0:
        raise JsonReportError("duration_s must be a non-negative number")
    output_sha = raw.get("output_sha256")
    if not isinstance(output_sha, str) or not output_sha:
        output_sha = _sha256_text(output)
    expect_token = raw.get("expect_token")
    if expect_token is not None and not isinstance(expect_token, str):
        raise JsonReportError("expect_token must be a string or null")
    token_present = bool(raw.get("token_present", False))
    timed_out = bool(raw.get("timed_out", False))
    tests = parse_test_output(output)
    summary = summarize_tests(tests)
    sha = info.get("sha256")
    size = info.get("size")
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kind": "smoke",
        "ticket": ticket,
        "agent": agent,
        "run_id": run_id,
        "created_at": raw.get("created_at") if isinstance(raw.get("created_at"), str) else _utc_now(),
        "deliverable": {
            "path": deliverable_path,
            "sha256": sha if isinstance(sha, str) else None,
            "size": size if _is_int(size) else None,
        },
        "expect_token": expect_token,
        "token_present": token_present,
        "passed": passed,
        "status": "pass" if passed else "fail",
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_s": float(duration),
        "output": {
            "sha256": output_sha,
            "tail": tail,
            "lines": len(output.splitlines()),
        },
        "tests": tests,
        "summary": summary,
    }
    _raise_if_invalid(report)
    return report


def build_mint_report(ticket: str, run_id: str, deliverable: str, *,
                      passed: bool, sealed: bool, sha256: Optional[str] = None,
                      size: Optional[int] = None,
                      signature: Optional[str] = None,
                      receipt: Optional[str] = None,
                      agent: Optional[str] = None,
                      tests: Optional[Sequence[Mapping[str, Any]]] = None,
                      created_at: Optional[str] = None) -> dict[str, Any]:
    """Build the canonical mint stage report."""
    _require_nonempty_str(ticket, "ticket")
    _require_nonempty_str(run_id, "run_id")
    _require_nonempty_str(deliverable, "deliverable")
    if not isinstance(passed, bool) or not isinstance(sealed, bool):
        raise JsonReportError("passed and sealed must be booleans")
    path = Path(deliverable)
    if sha256 is None:
        if not path.is_file():
            raise JsonReportError(
                f"sha256 is required when deliverable does not exist: {deliverable}")
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if not isinstance(sha256, str) or not _SHA_RE.match(sha256):
        raise JsonReportError("sha256 must be a 64-character lowercase hex digest")
    if size is None and path.is_file():
        size = path.stat().st_size
    if size is not None and not _is_int(size):
        raise JsonReportError("size must be an integer or null")
    test_list = [dict(t) for t in (tests or ())]
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kind": "mint",
        "ticket": ticket,
        "agent": agent,
        "run_id": run_id,
        "created_at": created_at or _utc_now(),
        "deliverable": {"path": deliverable, "sha256": sha256, "size": size},
        "passed": passed,
        "sealed": sealed,
        "signature": signature,
        "receipt": receipt,
        "status": "pass" if (passed and sealed) else "fail",
        "tests": test_list,
        "summary": summarize_tests(test_list),
    }
    _raise_if_invalid(report)
    return report


def build_check_report(ticket: str, *, allowed: bool, mode: str, reason: str,
                       receipt: Optional[str] = None,
                       token: Optional[Any] = None,
                       run_id: Optional[str] = None,
                       created_at: Optional[str] = None) -> dict[str, Any]:
    """Build the canonical check/enforce-gate stage report."""
    _require_nonempty_str(ticket, "ticket")
    if not isinstance(allowed, bool):
        raise JsonReportError("allowed must be a boolean")
    _require_nonempty_str(mode, "mode")
    if not isinstance(reason, str):
        raise JsonReportError("reason must be a string")
    if receipt is not None and not isinstance(receipt, str):
        raise JsonReportError("receipt must be a string or null")
    if token is not None:
        if isinstance(token, bool):
            token = {"ok": token, "note": ""}
        elif isinstance(token, Mapping):
            token = {"ok": token.get("ok"), "note": token.get("note", "")}
        else:
            raise JsonReportError("token must be a bool, mapping or null")
        if token["ok"] is not None and not isinstance(token["ok"], bool):
            raise JsonReportError("token.ok must be a bool or null")
        if not isinstance(token["note"], str):
            raise JsonReportError("token.note must be a string")
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kind": "check",
        "ticket": ticket,
        "run_id": run_id,
        "created_at": created_at or _utc_now(),
        "allowed": allowed,
        "mode": mode,
        "reason": reason,
        "receipt": receipt,
        "token": token,
        "status": "allowed" if allowed else "denied",
    }
    _raise_if_invalid(report)
    return report


# ---- validation -----------------------------------------------------------------

def _validate_tests_and_summary(report: Mapping[str, Any], errors: list[str]) -> None:
    tests = report.get("tests")
    if not isinstance(tests, list):
        errors.append("tests must be a list")
        return
    valid = True
    for i, t in enumerate(tests):
        if not isinstance(t, Mapping):
            errors.append(f"tests[{i}] must be an object")
            valid = False
            continue
        if not isinstance(t.get("name"), str) or not t.get("name"):
            errors.append(f"tests[{i}].name must be a non-empty string")
            valid = False
        status = t.get("status")
        if status not in TEST_STATUSES:
            errors.append(f"tests[{i}].status invalid: {status!r}")
            valid = False
        if not isinstance(t.get("ok"), bool):
            errors.append(f"tests[{i}].ok must be a boolean")
            valid = False
        elif status in TEST_STATUSES and t["ok"] != (status == "passed"):
            errors.append(f"tests[{i}].ok inconsistent with status {status!r}")
    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        errors.append("summary must be an object")
    elif valid:
        expected = summarize_tests(tests)
        for key, value in expected.items():
            if summary.get(key) != value:
                errors.append(f"summary.{key} mismatch: {summary.get(key)!r} != {value}")


def validate_report(report: Any) -> list[str]:
    """Return a list of schema/consistency errors (empty means valid)."""
    errors: list[str] = []
    if not isinstance(report, Mapping):
        return ["report must be an object"]
    if report.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION!r}")
    kind = report.get("kind")
    if kind not in KINDS:
        errors.append(f"kind must be one of {KINDS}")
        return errors
    if "created_at" in report and not isinstance(report.get("created_at"), str):
        errors.append("created_at must be a string")
    if "agent" in report and report["agent"] is not None \
            and not isinstance(report["agent"], str):
        errors.append("agent must be a string or null")
    if "ticket" in report and report["ticket"] is not None and (
            not isinstance(report["ticket"], str) or not report["ticket"]):
        errors.append("ticket must be a non-empty string or null")
    if kind != "check":
        if not isinstance(report.get("run_id"), str) or not report.get("run_id"):
            errors.append("run_id must be a non-empty string")
    elif report.get("run_id") is not None and not isinstance(report.get("run_id"), str):
        errors.append("run_id must be a string or null")
    if kind == "check":
        if not isinstance(report.get("ticket"), str) or not report.get("ticket"):
            errors.append("ticket must be a non-empty string")
    if kind == "mint" and (not isinstance(report.get("ticket"), str)
                           or not report.get("ticket")):
        errors.append("ticket must be a non-empty string")

    deliv = report.get("deliverable")
    if kind in ("smoke", "mint"):
        if not isinstance(deliv, Mapping):
            errors.append("deliverable must be an object")
        else:
            if not isinstance(deliv.get("path"), str) or not deliv.get("path"):
                errors.append("deliverable.path must be a non-empty string")
            if deliv.get("sha256") is not None and not (
                    isinstance(deliv.get("sha256"), str)
                    and _SHA_RE.match(deliv["sha256"])):
                errors.append("deliverable.sha256 must be null or lowercase hex sha256")
            if deliv.get("size") is not None and not _is_int(deliv.get("size")):
                errors.append("deliverable.size must be an integer or null")
        if kind == "mint" and (not isinstance(deliv, Mapping)
                               or not deliv.get("sha256")):
            errors.append("deliverable.sha256 is required for mint")

    if kind == "smoke":
        if not isinstance(report.get("passed"), bool):
            errors.append("passed must be a boolean")
        else:
            expected_status = "pass" if report["passed"] else "fail"
            if report.get("status") != expected_status:
                errors.append(f"status must be {expected_status!r}")
        if not isinstance(report.get("token_present"), bool):
            errors.append("token_present must be a boolean")
        if report.get("expect_token") is not None and not isinstance(
                report.get("expect_token"), str):
            errors.append("expect_token must be a string or null")
        if not _is_int(report.get("returncode")):
            errors.append("returncode must be an integer")
        if not isinstance(report.get("timed_out"), bool):
            errors.append("timed_out must be a boolean")
        dur = report.get("duration_s")
        if not _is_num(dur) or not math.isfinite(float(dur)) or float(dur) < 0:
            errors.append("duration_s must be a non-negative number")
        output = report.get("output")
        if not isinstance(output, Mapping):
            errors.append("output must be an object")
        else:
            if not isinstance(output.get("sha256"), str) or not output.get("sha256"):
                errors.append("output.sha256 must be a non-empty string")
            if not isinstance(output.get("tail"), str):
                errors.append("output.tail must be a string")
            if output.get("lines") is not None and not _is_int(output.get("lines")):
                errors.append("output.lines must be an integer or null")
        _validate_tests_and_summary(report, errors)

    elif kind == "mint":
        passed = report.get("passed")
        sealed = report.get("sealed")
        if not isinstance(passed, bool):
            errors.append("passed must be a boolean")
        if not isinstance(sealed, bool):
            errors.append("sealed must be a boolean")
        if isinstance(passed, bool) and isinstance(sealed, bool):
            expected_status = "pass" if (passed and sealed) else "fail"
            if report.get("status") != expected_status:
                errors.append(f"status must be {expected_status!r}")
        for key in ("signature", "receipt"):
            if report.get(key) is not None and not isinstance(report.get(key), str):
                errors.append(f"{key} must be a string or null")
        _validate_tests_and_summary(report, errors)

    else:  # check
        allowed = report.get("allowed")
        if not isinstance(allowed, bool):
            errors.append("allowed must be a boolean")
        else:
            expected_status = "allowed" if allowed else "denied"
            if report.get("status") != expected_status:
                errors.append(f"status must be {expected_status!r}")
        if not isinstance(report.get("mode"), str) or not report.get("mode"):
            errors.append("mode must be a non-empty string")
        if not isinstance(report.get("reason"), str):
            errors.append("reason must be a string")
        if report.get("receipt") is not None and not isinstance(report.get("receipt"), str):
            errors.append("receipt must be a string or null")
        token = report.get("token")
        if token is not None:
            if not isinstance(token, Mapping):
                errors.append("token must be an object or null")
            else:
                if token.get("ok") is not None and not isinstance(token.get("ok"), bool):
                    errors.append("token.ok must be a bool or null")
                if not isinstance(token.get("note"), str):
                    errors.append("token.note must be a string")
    return errors


def _raise_if_invalid(report: Mapping[str, Any]) -> None:
    errors = validate_report(report)
    if errors:
        raise JsonReportError("invalid report: " + "; ".join(errors))


# ---- receipt chain ---------------------------------------------------------------

def merge_chain(smoke: Mapping[str, Any], mint: Mapping[str, Any],
                check: Mapping[str, Any]) -> dict[str, Any]:
    """Combine smoke/mint/check reports, verifying cross-stage consistency."""
    mismatches: list[str] = []
    stages: dict[str, Any] = {"smoke": smoke, "mint": mint, "check": check}
    for name, report in stages.items():
        for err in validate_report(report):
            mismatches.append(f"{name}: {err}")

    tickets = []
    for name in ("mint", "check"):
        t = stages[name].get("ticket") if isinstance(stages[name], Mapping) else None
        if isinstance(t, str) and t:
            tickets.append((name, t))
    if isinstance(smoke, Mapping) and isinstance(smoke.get("ticket"), str):
        tickets.append(("smoke", smoke["ticket"]))
    distinct_tickets = {t for _, t in tickets}
    if len(distinct_tickets) > 1:
        mismatches.append(
            "ticket mismatch: " + ", ".join(f"{n}={t}" for n, t in tickets))

    smoke_rid = smoke.get("run_id") if isinstance(smoke, Mapping) else None
    mint_rid = mint.get("run_id") if isinstance(mint, Mapping) else None
    if smoke_rid and mint_rid and smoke_rid != mint_rid:
        mismatches.append(f"run_id mismatch: smoke={smoke_rid} mint={mint_rid}")
    check_rid = check.get("run_id") if isinstance(check, Mapping) else None
    if check_rid and smoke_rid and check_rid != smoke_rid:
        mismatches.append(f"run_id mismatch: smoke={smoke_rid} check={check_rid}")

    if not (isinstance(smoke, Mapping) and smoke.get("passed") is True):
        mismatches.append("smoke: stage did not pass")
    if not (isinstance(mint, Mapping) and mint.get("passed") is True
            and mint.get("sealed") is True):
        mismatches.append("mint: stage not passed and sealed")
    if not (isinstance(check, Mapping) and check.get("allowed") is True):
        mismatches.append("check: stage not allowed")

    ticket = None
    for name in ("mint", "check", "smoke"):
        val = stages[name].get("ticket") if isinstance(stages[name], Mapping) else None
        if isinstance(val, str) and val:
            ticket = val
            break
    return {
        "schema": CHAIN_SCHEMA,
        "ticket": ticket,
        "run_id": smoke_rid if isinstance(smoke_rid, str) else None,
        "ok": not mismatches,
        "mismatches": mismatches,
        "stages": stages,
    }


# ---- serialization & CLI -----------------------------------------------------------

def to_json(report: Mapping[str, Any], indent: int = 2) -> str:
    return json.dumps(report, indent=indent)


def write_report(report: Mapping[str, Any], path: str | Path,
                 indent: int = 2) -> Path:
    p = Path(path)
    p.write_text(to_json(report, indent=indent), encoding="utf-8")
    return p


def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_099_wh_json_report.py")
    if suite.countTestCases() == 0:
        print("no wh json report tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": structured JSON Agora report formatter verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="wh_json_report",
        description="Structured JSON test output for Agora smoke/mint/check")
    parser.add_argument("command", choices=("smoke", "chain"))
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--ticket", default=None)
    parser.add_argument("--agent", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(args_list)

    try:
        loaded = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read input: {exc}", file=sys.stderr)
        return 2

    if args.command == "smoke":
        if len(loaded) != 1 or not isinstance(loaded[0], Mapping):
            print("error: smoke expects exactly one runner JSON object", file=sys.stderr)
            return 2
        try:
            report = build_smoke_report(loaded[0], ticket=args.ticket, agent=args.agent)
        except JsonReportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.out:
            try:
                write_report(report, args.out)
            except OSError as exc:
                print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
                return 2
        print(to_json(report))
        return 0

    # chain
    if len(loaded) != 3 or not all(isinstance(x, Mapping) for x in loaded):
        print("error: chain expects three report JSON objects", file=sys.stderr)
        return 2
    chain = merge_chain(loaded[0], loaded[1], loaded[2])
    if args.out:
        try:
            write_report(chain, args.out)
        except OSError as exc:
            print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
            return 2
    print(to_json(chain))
    return 0 if chain["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
