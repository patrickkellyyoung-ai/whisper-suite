# ATLAS-058: Epic 3 full GGUF Rust + Python integration suite.
#
# One gate over the whole Epic 3 GGUF stack:
#   * cargo --lib `gguf::` tests (metadata decoder, tensor validator,
#     header parser, zero-copy reader incl. metadata-only open, quant
#     descriptors, FFI) - must pass with ZERO compiler warnings.
#   * Python GgufTensorSource suites (source/dequantization, arch
#     normalization, tokenizer metadata).
#   * Parity and no-copy suites (GGUF vs safetensors byte parity,
#     zero-copy view/no-copy audits).
#   * Error-handling suite (corrupt/truncated fixtures rejected safely).
#
# Every suite is executed for real via subprocess; any failure, missing
# file, timeout, or cargo warning fails the whole gate. Prints
# ATLAS058_EPIC3_GGUF_OK only when every suite passes warning-free.
#
# Run: python tests/test_epic3_gguf.py
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"

PYTHON_SUITES = [
    "test_gguf_source_atlas050.py",   # GgufTensorSource + Q8 dequantization
    "test_gguf_arch_atlas049.py",     # architecture normalization
    "test_gguf_tokenizer_atlas048.py",  # embedded tokenizer metadata
    "test_gguf_parity.py",            # GGUF <-> safetensors parity
    "test_gguf_nocopy.py",            # zero-copy view audits
    "test_gguf_errors.py",            # corrupt-input rejection
    # NOTE: the ATLAS-040/042/045 Rust suites are covered natively by the
    # `cargo gguf::` run above (their Python harnesses only wrap cargo).
]


def run_command(argv: list[str], cwd: Path, timeout: int) -> tuple[int, str, float]:
    started = time.monotonic()
    try:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                              timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), time.monotonic() - started
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes)
               else (exc.stdout or ""))
        return 124, out + f"\nTIMEOUT after {timeout}s", time.monotonic() - started
    except OSError as exc:
        return 127, f"failed to launch {argv[0]}: {exc}", time.monotonic() - started


def main() -> int:
    results: list[tuple[str, bool, float, str]] = []

    # --- cargo gguf:: suite (must be 100% pass, zero warnings) ---
    # One retry is allowed ONLY for the transient Windows linker lock
    # (LNK1104: another swarm agent's cargo build holds atlas_core.dll);
    # any other failure is final and reported as-is.
    rc, out, dur = run_command(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML), "gguf::"],
        ROOT, timeout=900)
    if rc != 0 and ("LNK1104" in out or "cannot open file" in out):
        print("  cargo hit a transient linker lock (concurrent builds); retrying once after 10s…")
        time.sleep(10)
        rc2, out2, dur2 = run_command(
            ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML), "gguf::"],
            ROOT, timeout=900)
        rc, out, dur = rc2, out2, dur + dur2
    warnings = len(re.findall(r"(?m)^warning", out))
    passed_match = re.search(r"test result: ok\. (\d+) passed", out)
    passed = int(passed_match.group(1)) if passed_match else 0
    cargo_ok = rc == 0 and passed > 0 and warnings == 0
    detail = f"{passed} passed, {warnings} warnings, rc={rc}"
    if not cargo_ok:
        detail += "\n" + out[-1500:]
    results.append(("cargo gguf:: (--lib)", cargo_ok, dur, detail))

    # --- Python suites ---
    for name in PYTHON_SUITES:
        path = ROOT / "tests" / name
        if not path.is_file():
            results.append((name, False, 0.0, "MISSING FILE"))
            continue
        rc, out, dur = run_command([sys.executable, str(path)], ROOT, timeout=600)
        ok = rc == 0
        tail = out.strip().splitlines()[-1] if out.strip() else ""
        detail = f"rc={rc} :: {tail[:160]}"
        if not ok:
            detail += "\n" + out[-1500:]
        results.append((name, ok, dur, detail))

    # --- report ---
    print("ATLAS-058 Epic 3 GGUF integration gate")
    failures = 0
    for name, ok, dur, detail in results:
        mark = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"  [{mark}] {name:<38} {dur:6.2f}s  {detail.splitlines()[0] if detail else ''}")
        if not ok:
            print("       " + "\n       ".join(detail.splitlines()[1:])[:1500])

    total_passed = sum(1 for _, ok, _, _ in results if ok)
    print(f"suites: {total_passed}/{len(results)} passed")
    if failures:
        print(f"ATLAS-058 FAIL: {failures} suite(s) failed")
        return 1
    print("ATLAS-058 PASS: cargo gguf:: + Python GgufTensorSource/parity/no-copy/errors suites 100% pass, zero cargo warnings")
    print("ATLAS058_EPIC3_GGUF_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
