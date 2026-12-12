"""ATLAS-072: run the real Rust corrupt-file tests via cargo. Pass token: ATLAS-072 PASS"""
import re
import subprocess
import sys

CRATE = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core"
EXPECTED = 13


def main() -> int:
    r = subprocess.run(["cargo", "test", "--test", "st_corrupt"],
                       cwd=CRATE, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print(out[-1800:])
    m = re.search(r"test result: ok\. (\d+) passed; 0 failed", out)
    if r.returncode != 0 or not m or int(m.group(1)) < EXPECTED:
        print("ATLAS-072 FAIL")
        return 1
    print(f"corrupt tests passed: {m.group(1)}")
    print("ATLAS-072 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
