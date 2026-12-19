"""SILICON-085: Track 3 Transformer, Attention & MoE Gate QA.

Hard gate over the Track 3 wave (native transformer / attention /
MoE CUDA kernels):

1. **Kernel census** - every module under ``atlas/silicon/kernels/``
   imports cleanly (RMSNorm, QK-norm, fused add+norm, SwiGLU,
   softmax-cap, residual, FlashAttention decode, MoE router, warp
   ops, layout, quant GEMV/GEMM, and the rest of the bank).
2. **Completed-wave suites** - every ``tests/silicon`` suite for a
   Track 3 ticket (056-070) that is COMPLETED in the Agora ledger
   passes when executed (script mode, pytest fallback, one
   sequential retry).  Suites for tickets still in flight are
   reported as pending, never silently skipped.
3. **Bridge liveness** - the NVRTC CUDA driver loads and enumerates
   the live GPUs.
4. **Zero-llama scan** - no llama/ggml imports or loader calls in
   ``atlas/silicon/kernels/``.

Run: python tests/silicon/test_silicon_085_track3_gate.py
"""
from __future__ import annotations

import ast
import importlib
import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT.parent / "swarm_agora" / "agora.db"
KERNELS = ROOT / "atlas" / "silicon" / "kernels"
TRACK3_NUMBERS = set(range(56, 71))
_SUITE_RE = re.compile(r"test_silicon_(\d+)_")


def completed_numbers() -> set:
    assert DB.is_file(), f"Agora ledger missing at {DB}"
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id FROM bounties WHERE status = 'COMPLETED'").fetchall()
    finally:
        con.close()
    out = set()
    for (tid,) in rows:
        m = re.fullmatch(r"SILICON-(\d+)", tid or "")
        if m:
            out.add(int(m.group(1)))
    return out


def run_cmd(argv, timeout=900):
    started = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), \
            time.perf_counter() - started
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s", time.perf_counter() - started


def attempt_suite(path: Path):
    rc, out, _ = run_cmd([sys.executable, str(path)], timeout=600)
    if rc == 0:
        return True, "script", out.strip().splitlines()[-1:]
    rc2, out2, _ = run_cmd([sys.executable, "-m", "pytest", str(path), "-q",
                            "-p", "no:cacheprovider"], timeout=600)
    if rc2 == 0:
        return True, "pytest", out2.strip().splitlines()[-1:]
    return False, "script+pytest", (out + "\n" + out2)[-1200:]


def gate_kernel_census() -> str:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    modules = sorted(p.stem for p in KERNELS.glob("*.py") if p.stem != "__init__")
    assert len(modules) >= 25, f"expected >=25 kernel modules, found {len(modules)}"
    for required in ("rmsnorm_cu", "qknorm_cu", "fused_add_norm_cu", "swiglu_cu",
                     "softmax_cap_cu", "residual_cu", "flash_decode_cu",
                     "moe_router_cu", "warp_ops"):
        assert required in modules, f"missing Track 3 kernel module {required}"
    bad = []
    for stem in modules:
        try:
            importlib.import_module(f"atlas.silicon.kernels.{stem}")
        except Exception as exc:  # noqa: BLE001 - census reports any import failure
            bad.append(f"{stem}: {type(exc).__name__}: {exc}")
    assert not bad, "; ".join(bad)
    return f"{len(modules)} kernel modules import clean"


def gate_zero_llama_scan() -> str:
    findings = []
    for path in sorted(KERNELS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) \
                    else ([node.module] if node.module else [])
                for nm in names:
                    low = nm.lower()
                    if low.startswith("atlas."):
                        continue
                    if "llama" in low or low.startswith("ggml"):
                        findings.append(f"{path.name}:{node.lineno} import {nm}")
            elif isinstance(node, ast.Call):
                func = node.func
                fname = func.attr if isinstance(func, ast.Attribute) else \
                    (func.id if isinstance(func, ast.Name) else "")
                if fname in ("CDLL", "WinDLL", "load_library", "Popen", "system", "run", "call"):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            low = sub.value.lower()
                            if "llama" in low or "ggml-" in low:
                                findings.append(
                                    f"{path.name}:{node.lineno} {fname} -> {sub.value[:60]!r}")
    assert findings == [], findings[:10]
    return "0 llama/ggml imports or loader calls in kernels/"


def gate_bridge_live() -> str:
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available(), "CUDA required for Track 3 gate"
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    return f"{drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)"


def main() -> int:
    results: list = []

    for name, fn in (("kernel census", gate_kernel_census),
                     ("zero-llama scan", gate_zero_llama_scan),
                     ("bridge liveness", gate_bridge_live)):
        t0 = time.perf_counter()
        try:
            detail = fn()
            results.append((name, True, time.perf_counter() - t0, detail))
        except Exception as exc:  # noqa: BLE001 - gate reports any failure mode
            results.append((name, False, time.perf_counter() - t0, str(exc)))

    completed = completed_numbers()
    hard, pending = [], []
    for f in sorted((ROOT / "tests" / "silicon").glob("*.py")):
        m = _SUITE_RE.search(f.name)
        if not m or int(m.group(1)) not in TRACK3_NUMBERS:
            continue
        (hard if int(m.group(1)) in completed else pending).append(f)
    assert len(hard) >= 7, f"expected >=7 completed Track3 suites, found {len(hard)}"
    print(f"gate: {len(hard)} completed Track3 suites "
          f"({len(pending)} pending on open tickets)")

    def job(path):
        start = time.perf_counter()
        ok, how, detail = attempt_suite(path)
        return path, ok, how, time.perf_counter() - start, detail

    outcomes: dict = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path, ok, how, dur, detail in pool.map(job, hard):
            outcomes[path] = (ok, how, dur, detail)
    for path in [p for p in hard if not outcomes[p][0]]:
        ok, how, detail = attempt_suite(path)
        if ok:
            outcomes[path] = (True, how + "+retry", outcomes[path][2], detail)
            print(f"  retry-pass {path.name} via {how}")
    failures = [(p, d) for p, (ok, _, _, d) in outcomes.items() if not ok]
    passed = len(hard) - len(failures)
    results.append((f"track3 suites ({passed}/{len(hard)} passed, {len(pending)} pending)",
                    not failures, sum(v[2] for v in outcomes.values()),
                    "\n".join(f"{p.name}: {d}" for p, d in failures[:3])))

    print("SILICON-085 Track 3 Transformer, Attention & MoE gate")
    failed = 0
    for name, ok, dur, detail in results:
        if not ok:
            failed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} {dur:7.2f}s  {detail if ok else ''}")
        if not ok and detail:
            print("       " + "\n       ".join(str(detail).splitlines()[-10:]))
    print(f"gates: {len(results) - failed}/{len(results)} passed; "
          f"suites {passed}/{len(hard)}; pending: {len(pending)}")
    if failed:
        print(f"WHISP-SILICON-085 FAIL: {failed} gate(s) red")
        return 1
    print("WHISP-SILICON-085 PASS: Track 3 Transformer, Attention & MoE gate green")
    print("SILICON085_TRACK3_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
