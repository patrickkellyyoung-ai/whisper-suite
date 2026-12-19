"""Agora receipt runner native ``.wh`` test execution adapter (WHISP2-086).

Whisper Lang v2.0 Pillar 3: swarm tooling. Runs ``.wh`` test programs natively
through the Whisper VM (``run_whisper_program`` — no Python wrapper script
needed), captures stdout/return value/timing, checks the pass token, and emits
a payload in the same schema the Agora ``runner_cli smoke`` produces:

    run_id, kind, command, cwd, returncode, passed, duration_s,
    expect_token, token_present, output, output_sha256, output_tail,
    deliverable, deliverable_info, created_at, mode, error, return_value

It also exposes helpers that translate a native run into the structures
``swarm_cli_bodies/agora_finish.py::finish_ticket`` expects:

    result.to_receipt_entry() -> {"ok": bool, "cmd": ..., "output_tail": ...}
    result.to_receipt_files() -> [{"path": wh_path, "sha256": source_sha}]

Test contract for ``.wh`` programs:
  * optional token declaration comment: ``# token: MY_TICKET_OK`` (or ``//``),
  * ``fn main()`` returns ``true`` or an explicit token string, and/or
  * prints the pass token to stdout,
  * raising (e.g. failed ``assert``) or returning ``false`` = test failure.

CLI:
    python agora_wh_runner.py file.wh [--token TOKEN] [--json] [--out FILE]
    python agora_wh_runner.py a.wh b.wh [--fail-fast] [--json]
    python agora_wh_runner.py            # no args: run bundled tests
Exit codes: 0 all passed, 1 test failure, 2 usage/read error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]   # .../whisper_lang
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

PASS_TOKEN = "WHISP2_086_OK"
ADAPTER_MODE = "wh-native"

_TOKEN_DECL_RE = re.compile(
    r"(?m)^\s*(?:#|//)\s*(?:pass[-_ ]?token|token)\s*[:=]\s*([A-Z][A-Z0-9_]*_OK)\b")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{3,63}$")


class WhRunnerError(RuntimeError):
    """Raised for missing/invalid .wh inputs or adapter misuse."""


def declared_token(source: str) -> Optional[str]:
    """Return the pass token declared in a comment, if any."""
    match = _TOKEN_DECL_RE.search(source)
    return match.group(1) if match else None


def source_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


@dataclass
class WhTestResult:
    deliverable: str
    run_id: str
    passed: bool
    token: Optional[str]
    token_present: bool
    returncode: int
    output: str
    output_sha256: str
    duration_s: float
    error: Optional[str]
    return_value: Any
    source_sha256: str
    source_bytes: int
    created_at: str
    mode: str = ADAPTER_MODE

    @property
    def output_tail(self, limit: int = 2000) -> str:
        return self.output[-limit:]

    def as_dict(self) -> dict[str, Any]:
        return {
            "deliverable": self.deliverable,
            "run_id": self.run_id,
            "passed": self.passed,
            "token": self.token,
            "token_present": self.token_present,
            "returncode": self.returncode,
            "output": self.output,
            "output_sha256": self.output_sha256,
            "duration_s": self.duration_s,
            "error": self.error,
            "return_value": _jsonable(self.return_value),
            "source_sha256": self.source_sha256,
            "source_bytes": self.source_bytes,
            "created_at": self.created_at,
            "mode": self.mode,
        }

    def to_smoke_payload(self) -> dict[str, Any]:
        """Payload compatible with Agora runner_cli smoke JSON schema."""
        path = Path(self.deliverable)
        return {
            "run_id": self.run_id,
            "kind": "wh-smoke",
            "argv": [str(path)],
            "command": f"wh-native {path}",
            "cwd": str(path.parent),
            "returncode": self.returncode,
            "passed": self.passed,
            "timed_out": False,
            "duration_s": self.duration_s,
            "expect_token": self.token,
            "token_present": self.token_present,
            "output": self.output,
            "output_sha256": self.output_sha256,
            "output_tail": self.output_tail,
            "deliverable": self.deliverable,
            "deliverable_info": {
                "path": self.deliverable,
                "sha256": self.source_sha256,
                "size": self.source_bytes,
                "language": "wh",
            },
            "created_at": self.created_at,
            "mode": self.mode,
            "error": self.error,
            "return_value": _jsonable(self.return_value),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_smoke_payload(), indent=indent)

    # -- Agora finish_ticket adapter helpers --------------------------------
    def to_receipt_entry(self) -> dict[str, Any]:
        return {
            "ok": self.passed,
            "cmd": f"wh-native {self.deliverable}",
            "output_tail": self.output_tail or (self.error or ""),
            "run_id": self.run_id,
            "duration_s": self.duration_s,
        }

    def to_receipt_files(self) -> list[dict[str, str]]:
        return [{"path": self.deliverable, "sha256": self.source_sha256}]


def _make_run_id(path: Path, source_sha: str, token: Optional[str]) -> str:
    seed = f"{path.resolve()}:{source_sha}:{token or ''}".encode("utf-8")
    return "smoke-" + hashlib.sha256(seed).hexdigest()[:12]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_wh_test(wh_path: str | Path, token: Optional[str] = None, *,
                run_id: Optional[str] = None,
                extra_env: Optional[Mapping[str, Any]] = None) -> WhTestResult:
    """Execute one ``.wh`` test natively and return a WhTestResult."""
    path = Path(wh_path)
    if not path.is_file():
        raise WhRunnerError(f"wh test file not found: {path}")
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise WhRunnerError(f"cannot read {path}: {exc}") from exc
    code_lines = [
        ln for ln in source.splitlines()
        if ln.strip() and not ln.lstrip().startswith(("#", "//"))
    ]
    if not code_lines:
        raise WhRunnerError(f"wh test file is empty: {path}")

    if run_id is not None:
        if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
            raise WhRunnerError(f"invalid run_id {run_id!r}")
        rid = run_id
    else:
        rid = _make_run_id(path, source_sha256(source), token)

    expect_token = token if token is not None else declared_token(source)
    start = time.perf_counter()
    error: Optional[str] = None
    ret: Any = None
    printed: list[str] = []
    try:
        from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: PLC0415

        ret, printed, _env = run_whisper_program(
            source,
            source_path=path.resolve(),
            extra_env=dict(extra_env) if extra_env else None,
            call_main=True,
            capture_stdout=True,
        )
    except Exception as exc:  # noqa: BLE001 - report any VM/compile failure
        error = f"{type(exc).__name__}: {exc}"
    duration_s = round(time.perf_counter() - start, 6)

    output = "\n".join(str(line) for line in printed)
    token_present = True if expect_token is None else (
        expect_token in output
        or (isinstance(ret, str) and expect_token in ret)
    )

    if error is not None:
        passed = False
    elif ret is False:
        passed = False
    elif expect_token is not None:
        passed = token_present
    else:
        passed = bool(ret is not None or output.strip())

    if error is not None and not output:
        output_for_hash = ""
    else:
        output_for_hash = output
    output_sha = hashlib.sha256(output_for_hash.encode("utf-8")).hexdigest()
    src_sha = source_sha256(source)

    return WhTestResult(
        deliverable=str(path.resolve()),
        run_id=rid,
        passed=passed,
        token=expect_token,
        token_present=token_present,
        returncode=0 if passed else 1,
        output=output,
        output_sha256=output_sha,
        duration_s=duration_s,
        error=error,
        return_value=_jsonable(ret),
        source_sha256=src_sha,
        source_bytes=len(source.encode("utf-8")),
        created_at=_utc_now(),
    )


def run_wh_suite(paths: Sequence[str | Path], token: Optional[str] = None, *,
                 fail_fast: bool = False,
                 extra_env: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Run several .wh tests, aggregating results into one suite report."""
    if not paths:
        raise WhRunnerError("no .wh files provided")
    results: list[WhTestResult] = []
    for p in paths:
        res = run_wh_test(p, token=token, extra_env=extra_env)
        results.append(res)
        if fail_fast and not res.passed:
            break
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    seed = "|".join(r.run_id for r in results)
    suite_id = "wh-suite-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return {
        "suite_run_id": suite_id,
        "passed": failed_count == 0,
        "total": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "duration_s": round(sum(r.duration_s for r in results), 6),
        "results": [r.to_smoke_payload() for r in results],
    }


def format_summary(suite: Mapping[str, Any]) -> str:
    lines = [
        f"{suite['suite_run_id']}: {suite['passed_count']}/{suite['total']} passed "
        f"({suite['duration_s']}s)"
    ]
    for res in suite["results"]:
        status = "PASS" if res["passed"] else "FAIL"
        lines.append(f"  {status} {res['deliverable']} [{res['run_id']}]")
        if not res["passed"]:
            detail = res.get("error") or f"token {res.get('expect_token')!r} not found"
            lines.append(f"       {detail}")
    return "\n".join(lines)


def write_payload(payload: Mapping[str, Any], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


# ---- CLI ---------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_086_agora_wh_runner.py")
    if suite.countTestCases() == 0:
        print("no agora wh runner tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": Agora native .wh test runner adapter verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="agora_wh_runner",
        description="Agora receipt runner native .wh test execution adapter")
    parser.add_argument("files", nargs="*", help=".wh test files")
    parser.add_argument("--token", default=None, help="expected pass token")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--out", default=None, help="write JSON payload to file")
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop suite after first failure")
    args = parser.parse_args(args_list)
    if not args.files:
        return _run_self_tests()
    if len(args.files) == 1:
        try:
            res = run_wh_test(args.files[0], token=args.token)
        except WhRunnerError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        payload = res.to_smoke_payload()
        if args.out:
            write_payload(payload, args.out)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"{'PASS' if res.passed else 'FAIL'} {res.deliverable} "
                  f"[{res.run_id}] {res.duration_s}s")
            if res.output:
                print(res.output)
            if res.error:
                print(f"error: {res.error}", file=sys.stderr)
        return 0 if res.passed else 1
    try:
        suite = run_wh_suite(args.files, token=args.token, fail_fast=args.fail_fast)
    except WhRunnerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        write_payload(suite, args.out)
    if args.json:
        print(json.dumps(suite, indent=2))
    else:
        print(format_summary(suite))
    return 0 if suite["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
