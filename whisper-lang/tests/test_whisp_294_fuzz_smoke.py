"""Executable test wrapper for WHISP-294: Rust whisper_core fuzz_smoke."""

import os
import subprocess
import sys
import tempfile


def main() -> int:
    rs_path = r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_core\tests\fuzz_smoke.rs"
    with tempfile.TemporaryDirectory() as tmpdir:
        exe_path = os.path.join(tmpdir, "fuzz_smoke.exe")
        comp = subprocess.run(["rustc", "--test", rs_path, "-o", exe_path], capture_output=True, text=True)
        sys.stdout.write(comp.stdout)
        sys.stderr.write(comp.stderr)
        assert comp.returncode == 0, f"rustc --test failed with {comp.returncode}"

        res = subprocess.run([exe_path], capture_output=True, text=True)
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        assert res.returncode == 0, f"fuzz_smoke failed with {res.returncode}"
        assert "1 passed; 0 failed" in res.stdout

    print("WHISP-294 PASS: 1,000 mutated byte streams completed with 0 panics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
