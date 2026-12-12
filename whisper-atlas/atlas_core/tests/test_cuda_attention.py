import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = subprocess.run(
    ["cargo", "test", "--manifest-path", str(ROOT / "Cargo.toml"), "--lib", "cuda::kernels::attention::tests"],
    capture_output=True,
    text=True,
)
print(r.stdout)
if r.returncode != 0:
    print(r.stderr, file=sys.stderr)
    raise SystemExit(r.returncode)
print("ATLAS-194 PASS: Native CUDA GQA causal attention PTX kernel matched reference within 1e-4.")
