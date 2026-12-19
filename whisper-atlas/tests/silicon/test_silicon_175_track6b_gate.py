"""SILICON-175: Track 6B WGSL Quantized Kernels Gate QA.

Hard gate over the Track 6B WGSL wave:

1. **wgpu bridge liveness** - the universal wgpu driver loads and
   enumerates at least one live adapter (NVIDIA/Intel Vulkan here).
2. **Shader census** - WGSL compute shaders are present across the
   silicon tree (``@compute`` entry points in atlas/silicon modules).
3. **Completed-wave suites** - every ``tests/silicon`` suite for a
   Track 6B ticket (155-175) that is COMPLETED in the Agora ledger
   passes when executed (script mode, pytest fallback, one
   sequential retry).  Suites for tickets still in flight are
   reported as pending, never silently skipped.
4. **Zero-llama scan** - no llama/ggml imports or loader calls in
   ``atlas/silicon/``.

Run: python tests/silicon/test_silicon_175_track6b_gate.py
"""
from __future__ import annotations

import ast
import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT.parent / "swarm_agora" / "agora.db"
SILICON = ROOT / "atlas" / "silicon"
TRACK6B_NUMBERS = set(range(155, 176))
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


def gate_bridge_live() -> str:
    from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver
    adapters = WgpuComputeDriver.list_adapters()
    assert len(adapters) >= 1, "no wgpu adapters enumerated"
    drv = get_wgpu_driver()
    desc = f"{drv.info.device} ({drv.info.backend_type})" \
        if getattr(drv, "info", None) is not None else "driver loaded"
    return f"{len(adapters)} adapter(s); primary {desc}"


def gate_shader_census() -> str:
    hits = []
    for path in sorted(SILICON.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count("@compute")
        if count:
            hits.append((path.relative_to(ROOT).as_posix(), count))
    total = sum(c for _, c in hits)
    assert total >= 3, f"expected >=3 WGSL @compute entry points, found {total} in {hits}"
    return f"{total} WGSL @compute entry point(s) in {len(hits)} file(s)"


def gate_zero_llama_scan() -> str:
    findings = []
    for path in sorted(SILICON.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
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
    return "0 llama/ggml imports or loader calls in atlas/silicon/"


def main() -> int:
    results: list = []

    for name, fn in (("wgpu bridge liveness", gate_bridge_live),
                     ("shader census", gate_shader_census),
                     ("zero-llama scan", gate_zero_llama_scan)):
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
        if not m or int(m.group(1)) not in TRACK6B_NUMBERS:
            continue
        (hard if int(m.group(1)) in completed else pending).append(f)
    assert len(hard) >= 5, f"expected >=5 completed Track6B suites, found {len(hard)}"
    print(f"gate: {len(hard)} completed Track6B suites "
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
    results.append((f"track6b suites ({passed}/{len(hard)} passed, {len(pending)} pending)",
                    not failures, sum(v[2] for v in outcomes.values()),
                    "\n".join(f"{p.name}: {d}" for p, d in failures[:3])))

    print("SILICON-175 Track 6B WGSL Quantized Kernels gate")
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
        print(f"WHISP-SILICON-175 FAIL: {failed} gate(s) red")
        return 1
    print("WHISP-SILICON-175 PASS: Track 6B WGSL Quantized Kernels gate green")
    print("SILICON175_TRACK6B_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
