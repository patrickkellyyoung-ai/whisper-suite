import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = subprocess.run(
    ["cargo", "test", "--manifest-path", str(ROOT / "Cargo.toml"), "--lib", "cuda::ptx::tests"],
    capture_output=True,
    text=True,
)
print(r.stdout)
if r.returncode != 0:
    print(r.stderr, file=sys.stderr)
    raise SystemExit(r.returncode)
print("ATLAS-190 PASS: PTX vec_add kernel executed on RTX 3050.")
