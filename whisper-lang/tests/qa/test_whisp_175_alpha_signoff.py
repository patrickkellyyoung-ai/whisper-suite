# WHISP-175: Whisper 0.1 Alpha final release qualification sign-off.
#
# The release gate: runs the proven core suites end-to-end and only
# signs off when EVERY gate passes:
#   * cargo test (whisper_core full library suite)
#   * WIR core + optimizer (051/056)
#   * runtime values (058) and target abstraction (062)
#   * bytecode VM harness (068, cargo-backed)
#   * formatter idempotency/semantics (105)
#   * full CLI toolchain integration (145: new/fmt/lint/test/build/pkg)
#   * no-copy census (no weight files outside fixtures/)
#
# Any missing suite, failure, or timeout fails the sign-off loudly
# with per-gate detail. Prints WHISP175_ALPHA_SIGNOFF_OK only on a
# clean sweep.
#
# Run: python tests/qa/test_whisp_175_alpha_signoff.py
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CARGO_TOML = ROOT / "whisper_core" / "Cargo.toml"

PYTHON_GATES = [
    "tests/test_whisp_051_wir.py",
    "tests/test_whisp_056_opt_const.py",
    "tests/test_whisp_058_values.py",
    "tests/test_whisp_062_target.py",
    "tests/test_whisp_068_vm.py",
    "tests/test_whisp_105_formatter.py",
    "tests/qa/test_whisp_145_toolchain_int.py",
]


def run(argv: list[str], timeout: int) -> tuple[int, str, float]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), time.perf_counter() - started
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, out + f"\nTIMEOUT after {timeout}s", time.perf_counter() - started


def main() -> int:
    results: list[tuple[str, bool, float, str]] = []

    # Gate 1: whisper_core cargo suite.
    rc, out, dur = run(["cargo", "test", "--quiet", "--lib",
                        "--manifest-path", str(CARGO_TOML)], timeout=1800)
    passed = sum(int(m) for m in re.findall(r"(\d+) passed", out))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", out))
    ok = rc == 0 and failed == 0 and passed > 0
    results.append((f"cargo whisper_core ({passed} passed)", ok, dur,
                    "" if ok else out[-1500:]))

    # Gates 2..N: Python suites, each executed for real.
    for rel in PYTHON_GATES:
        path = ROOT / rel
        if not path.is_file():
            results.append((rel, False, 0.0, "MISSING SUITE FILE"))
            continue
        rc, out, dur = run([sys.executable, str(path)], timeout=1200)
        ok = rc == 0
        tail = out.strip().splitlines()[-1] if out.strip() else ""
        results.append((rel, ok, dur, "" if ok else f"rc={rc} :: {tail}\n" + out[-1200:]))

    # Final gate: no-copy census over the whole project tree.
    outsiders = []
    skip = {"target", "venv", ".venv", "node_modules", ".git", "__pycache__"}
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".gguf", ".safetensors"):
            rel = p.relative_to(ROOT).as_posix()
            if rel.split("/")[0] not in skip and not rel.startswith("fixtures/"):
                outsiders.append(rel)
    results.append((f"no-copy census ({len(outsiders)} outsiders)", not outsiders, 0.0,
                    "" if not outsiders else ", ".join(outsiders[:10])))

    print("WHISP-175 alpha sign-off gate")
    failures = 0
    for name, ok, dur, detail in results:
        mark = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"  [{mark}] {name:<52} {dur:6.2f}s")
        if not ok and detail:
            print("       " + "\n       ".join(detail.splitlines()[-12:]))
    print(f"gates: {len(results) - failures}/{len(results)} passed")
    if failures:
        print(f"WHISP-175 FAIL: {failures} gate(s) blocking alpha sign-off")
        return 1
    print("WHISP-175 PASS: Whisper 0.1 Alpha qualification sign-off - all gates green")
    print("WHISP175_ALPHA_SIGNOFF_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
