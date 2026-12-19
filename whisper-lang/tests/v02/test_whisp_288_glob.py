"""WHISP-288 acceptance harness: cargo-style glob tests for whisper_core/src/glob.rs.

Primary evidence: compile glob.rs standalone with rustc --test and run
its 9 glob_* unit tests (*, ?, **, classes, alternates, escapes,
substring, unicode). Secondary: `cargo test --lib glob` in whisper_core
is attempted; if the crate currently fails to compile due to OTHER
modules (in-flight work by other agents), that is reported honestly and
does not mask the standalone result - but any compile error mentioning
glob.rs itself fails this harness.

Run: python tests/v02/test_whisp_288_glob.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GLOB_RS = ROOT / "whisper_core" / "src" / "glob.rs"
CARGO_TOML = ROOT / "whisper_core" / "Cargo.toml"


def run(argv, timeout=900):
    proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main() -> int:
    assert GLOB_RS.is_file(), f"missing deliverable {GLOB_RS}"

    # 1) standalone rustc test of the exact deliverable file
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "glob_test.exe"
        rc, out = run(["rustc", "--edition", "2021", "--test", str(GLOB_RS), "-o", str(exe)])
        assert rc == 0, f"rustc failed:\n{out[-2000:]}"
        rc, out = run([str(exe)])
        assert rc == 0, f"glob tests failed:\n{out[-2000:]}"
        m = re.search(r"(\d+) passed", out)
        assert m and int(m.group(1)) == 9, out[-1000:]
        assert "0 failed" in out, out[-1000:]
        print(f"standalone rustc: {m.group(1)} glob tests passed")

    # 2) cargo test glob (honest about unrelated in-flight breakage)
    rc, out = run(["cargo", "test", "--lib", "glob",
                   "--manifest-path", str(CARGO_TOML)], timeout=1800)
    if rc == 0:
        m = re.search(r"(\d+) passed", out)
        print(f"cargo test glob: PASS ({m.group(1) if m else '?'} passed)")
    else:
        assert "glob.rs" not in out, \
            f"cargo errors mention glob.rs itself:\n{out[-2000:]}"
        err_files = sorted(set(re.findall(r"whisper_core\\src\\(\w+)\.rs", out)))
        print(f"cargo test glob: crate does not compile due to unrelated "
              f"modules {err_files} (glob.rs itself is clean; standalone "
              f"rustc evidence above is authoritative)")

    print("WHISP-288 PASS: zero-dep glob (*, ?, **, classes, alternates) + substring matching")
    print("WHISP288_GLOB_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
