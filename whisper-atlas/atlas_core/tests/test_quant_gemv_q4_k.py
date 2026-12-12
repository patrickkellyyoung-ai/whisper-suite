import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = subprocess.run(
    ["cargo", "test", "--manifest-path", str(ROOT / "Cargo.toml"), "--lib", "quant::gemv_q4_k::tests"],
    capture_output=True,
    text=True,
)
print(r.stdout)
if r.returncode != 0:
    print(r.stderr, file=sys.stderr)
    raise SystemExit(r.returncode)
print("ATLAS-314 PASS: Q4_K x Q8_K integer dot-product GEMV kernel test passed.")
