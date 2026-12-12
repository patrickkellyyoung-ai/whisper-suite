"""ATLAS-331: run the real Rust IQ2_XS decoder tests via cargo. Pass token: ATLAS-331 PASS"""
import re
import subprocess
import sys

CRATE = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core"
EXPECTED = 12


def main() -> int:
    r = subprocess.run(["cargo", "test", "--lib", "quant::iq2_xs"],
                       cwd=CRATE, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print(out[-1800:])
    m = re.search(r"test result: ok\. (\d+) passed; 0 failed", out)
    if r.returncode != 0 or not m or int(m.group(1)) < EXPECTED:
        print("ATLAS-331 FAIL")
        return 1
    print(f"quant::iq2_xs tests passed: {m.group(1)}")
    print("ATLAS-331 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
