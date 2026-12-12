"""ATLAS-111: run the real Rust Q4_0 kernel tests via cargo. Pass token: ATLAS-111 PASS"""
import re
import subprocess
import sys

CRATE = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core"
EXPECTED = 12


def main() -> int:
    r = subprocess.run(["cargo", "test", "--lib", "ops::quant_q4"],
                       cwd=CRATE, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print(out[-1800:])
    m = re.search(r"test result: ok\. (\d+) passed; 0 failed", out)
    if r.returncode != 0 or not m or int(m.group(1)) < EXPECTED:
        print("ATLAS-111 FAIL")
        return 1
    print(f"q4_0 tests passed: {m.group(1)}")
    print("ATLAS-111 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
