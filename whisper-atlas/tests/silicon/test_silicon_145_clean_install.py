"""SILICON-145: Clean-room v2.0 Pure-Silicon installation test.

Copies the project tree (atlas package + pyproject) into a temp
"clean room", performs a real ``pip install --no-deps --target``
into an isolated site directory, then runs a foreign-cwd subprocess
whose PYTHONPATH contains *only* that installed copy (project root
removed, ``bin/`` scrubbed from PATH).  The subprocess must import
the installed atlas package and execute real CUDA work (engine
add/RMSNorm vs torch), profile a synthetic MoE GGUF, and detect its
architecture - proving the v2.0 pure-silicon stack installs and runs
with zero llama.cpp binaries involved.

Run: python tests/silicon/test_silicon_145_clean_install.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests" / "silicon") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests" / "silicon"))

import torch  # noqa: E402

DRIVER = r'''
import json
import sys

import torch

import atlas
from atlas.silicon.arch_mapper import detect_architecture
from atlas.silicon.cli_prune import profile_gguf
from atlas.silicon.engine import AtlasPureSiliconEngine

site_prefix = sys.argv[1]
gguf_path = sys.argv[2]
assert atlas.__file__.startswith(site_prefix), atlas.__file__

eng = AtlasPureSiliconEngine(backend="cuda")
a = torch.randn(2048, device="cuda:0")
b = torch.randn(2048, device="cuda:0")
assert torch.allclose(eng.elementwise_add(a, b), a + b, atol=1e-5)
x = torch.randn(3, 64, device="cuda:0")
w = torch.randn(64, device="cuda:0")
ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
assert (eng.rmsnorm(x, w) - ref).abs().max().item() < 1e-5

prof = profile_gguf(gguf_path)
assert prof["n_experts"] == 4 and prof["architecture"] == "qwen4moe", prof
names = ["blk.0.ffn_gate_exps.weight", "blk.0.attn_q_norm.weight"]
det = detect_architecture({}, names)
assert det.is_moe

print("CLEANROOM_OK " + json.dumps({
    "atlas_file": atlas.__file__,
    "arch": prof["architecture"],
    "experts": prof["n_experts"],
    "backend": eng.backend,
}))
'''


def _copy_clean_tree(dst: Path) -> None:
    dst.mkdir(parents=True)
    shutil.copytree(
        ROOT / "atlas", dst / "atlas",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("pyproject.toml", "README.md"):
        src = ROOT / f
        if src.is_file():
            shutil.copy2(src, dst / f)


def test_pip_install_into_isolated_target():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src"
        _copy_clean_tree(src)
        site = td / "site"
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps",
             "--no-build-isolation", "--target", str(site), str(src)],
            capture_output=True, text=True, timeout=900)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode == 0, out[-2000:]
        assert (site / "atlas" / "silicon" / "engine.py").is_file()
        assert (site / "atlas" / "silicon" / "cli_prune.py").is_file()
        # no llama *binaries* ride along in the installed package
        # (legacy llama-named Python modules are source, not executables)
        llamas = [p.name for p in site.rglob("*llama*")
                  if p.is_file() and p.suffix.lower() in (".exe", ".dll", ".so", ".dylib")]
        assert llamas == [], llamas
        print(f"  pip install ok: {len(list((site / 'atlas').rglob('*.py')))} py files")


def test_installed_package_runs_cleanroom_subprocess():
    from test_silicon_109_moe_e2e import build_moe_gguf
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src"
        _copy_clean_tree(src)
        site = td / "site"
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps",
             "--no-build-isolation", "--target", str(site), str(src)],
            capture_output=True, text=True, timeout=900)
        assert proc.returncode == 0, (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]

        gguf = td / "model.gguf"
        build_moe_gguf(gguf, "qwen4moe", 4242)
        driver = td / "driver.py"
        driver.write_text(DRIVER, encoding="utf-8")
        foreign = td / "foreign"
        foreign.mkdir()

        env = dict(os.environ)
        env["PYTHONPATH"] = str(site)
        # scrub the project root and bin/ from PATH/PYTHONPATH
        bin_dir = str(ROOT / "bin").lower()
        env["PATH"] = ";".join(
            p for p in env.get("PATH", "").split(";")
            if p and p.lower() != bin_dir and str(ROOT).lower() not in p.lower())
        env.pop("PYTHONSAFEPATH", None)
        proc = subprocess.run(
            [sys.executable, str(driver), str(site), str(gguf)],
            cwd=foreign, env=env, capture_output=True, text=True, timeout=900)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode == 0, out[-2500:]
        assert "CLEANROOM_OK" in proc.stdout, proc.stdout
        print("  cleanroom subprocess:", proc.stdout.strip()[:160])


def test_pyproject_declares_no_llama_runtime_dep():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    low = text.lower()
    assert "llama" not in low.split("[project.optional-dependencies]")[0].split("dependencies =")[1].split("]")[0]
    assert 'name = "whisper-atlas"' in text


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-145 PASS: clean-room install ({len(tests)} tests)")
    print("SILICON145_CLEAN_INSTALL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
