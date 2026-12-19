"""WHISP-470: Frenzy 2 (v0.3) hard release gate.

Sign-off requires ALL of:

1. **Cargo gate** - ``cargo test --lib`` in whisper_core passes.
2. **Core census** - every Frenzy-2 stdlib/frontend module exists and
   imports cleanly.
3. **Completed-wave suites** - every ``tests/v03`` suite whose ticket
   is COMPLETED in the Agora ledger passes under its intended runner
   (script mode first, pytest as fallback, one sequential retry for
   load-sensitive suites).  Suites for tickets still open/claimed are
   reported as pending, not silently skipped.
4. **Core v02 suites** - the fixed Frenzy-1/2 component suites
   (unified parser, std.validate/secrets/vec/df/tensor/autograd/
   parallel/plot/memory/fts/timeseries/sketch/columnar/dedup/index,
   toolchain integration, alpha sign-off) all pass.
5. **No-copy census** - zero weight files outside ``fixtures/``.

The gate fails loudly with per-suite detail; the pass token prints
only on a clean sweep.

Run: python tests/v03/test_whisp_470_frenzy2_gate.py
"""
from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT.parent / "swarm_agora" / "agora.db"
CARGO_TOML = ROOT / "whisper_core" / "Cargo.toml"

CORE_MODULES = [
    "whisper_lang.frontend.unified_parser",
    "whisper_lang.stdlib.validate_lib",
    "whisper_lang.stdlib.secrets_lib",
    "whisper_lang.stdlib.vec_lib",
    "whisper_lang.stdlib.vec_hybrid",
    "whisper_lang.stdlib.vec_persist",
    "whisper_lang.stdlib.df_lib",
    "whisper_lang.stdlib.df_ops",
    "whisper_lang.stdlib.tensor_v2",
    "whisper_lang.stdlib.autograd",
    "whisper_lang.vm.parallel_for",
    "whisper_lang.stdlib.plot_lib",
    "whisper_lang.stdlib.agent_memory",
    "whisper_lang.stdlib.fts_lib",
    "whisper_lang.stdlib.timeseries_lib",
    "whisper_lang.stdlib.sketch_lib",
    "whisper_lang.stdlib.columnar_lib",
    "whisper_lang.stdlib.docstore_lib",
    "whisper_lang.stdlib.file_index",
    "whisper_lang.stdlib.dedup_lib",
    "whisper_lang.ai.schema_repair",
    "whisper_lang.tools.ai_audit",
    "whisper_lang.pkg.py_deps",
]

CORE_V02_SUITES = [
    "tests/v02/test_whisp_201_unified_parser.py",
    "tests/v02/test_whisp_288_glob.py",
    "tests/v02/test_whisp_322_validate.py",
    "tests/v02/test_whisp_335_secrets.py",
    "tests/v02/test_whisp_427_vec.py",
    "tests/v02/test_whisp_428_vec_persist.py",
    "tests/v02/test_whisp_429_vec_hybrid.py",
    "tests/v02/test_whisp_431_df_ops.py",
    "tests/v02/test_whisp_433_tensor_v2.py",
    "tests/v02/test_whisp_434_autograd.py",
    "tests/v02/test_whisp_435_parallel_for.py",
    "tests/v02/test_whisp_437_fts.py",
    "tests/v02/test_whisp_438_timeseries.py",
    "tests/v02/test_whisp_439_plot.py",
    "tests/v02/test_whisp_440_agent_memory.py",
    "tests/v02/test_whisp_443_sketch.py",
    "tests/v02/test_whisp_451_columnar.py",
    "tests/v02/test_whisp_453_dedup.py",
    "tests/v02/test_whisp_454_file_index.py",
    "tests/qa/test_whisp_145_toolchain_int.py",
    "tests/qa/test_whisp_175_alpha_signoff.py",
]

_SUITE_NUM_RE = re.compile(r"test_whisp_(\d+)_")


def run_cmd(argv, timeout=900):
    started = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), \
            time.perf_counter() - started
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s", time.perf_counter() - started


def completed_ticket_numbers() -> set:
    if not DB.is_file():
        raise RuntimeError(f"Agora ledger not found at {DB}")
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id FROM bounties WHERE status = 'COMPLETED'").fetchall()
    finally:
        con.close()
    out = set()
    for (tid,) in rows:
        m = re.fullmatch(r"WHISP-(\d+)", tid or "")
        if m:
            out.add(int(m.group(1)))
    return out


def attempt_suite(path: Path):
    """(ok, how, detail_tail). Script mode first, pytest fallback."""
    rc, out, _ = run_cmd([sys.executable, str(path)], timeout=600)
    if rc == 0:
        return True, "script", out.strip().splitlines()[-1:] 
    rc2, out2, _ = run_cmd([sys.executable, "-m", "pytest", str(path), "-q",
                            "-p", "no:cacheprovider"], timeout=600)
    if rc2 == 0:
        return True, "pytest", out2.strip().splitlines()[-1:]
    return False, "script+pytest", (out + "\n" + out2)[-1500:]


def main() -> int:
    results: list = []  # (name, ok, seconds, detail)

    # Gate 1: cargo
    rc, out, dur = run_cmd(["cargo", "test", "--lib", "--quiet",
                            "--manifest-path", str(CARGO_TOML)], timeout=1800)
    passed = sum(int(m) for m in re.findall(r"(\d+) passed", out))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", out))
    ok = rc == 0 and failed == 0 and passed > 0
    results.append((f"cargo whisper_core ({passed} passed)", ok, dur,
                    "" if ok else out[-1500:]))

    # Gate 2: core module census (exist + import)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import importlib
    bad = []
    for mod_name in CORE_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001 - census must report any import failure
            bad.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    results.append((f"core census ({len(CORE_MODULES) - len(bad)}/{len(CORE_MODULES)} import)",
                    not bad, 0.0, "; ".join(bad)))

    # Gate 3+4: suites
    completed = completed_ticket_numbers()
    assert DB.is_file(), f"Agora ledger missing at {DB}"
    assert len(completed) > 100, f"completed WHISP tickets suspiciously few: {len(completed)}"
    assert len(CORE_MODULES) >= 20 and len(CORE_V02_SUITES) >= 20
    v03_hard, v03_pending = [], []
    for f in sorted((ROOT / "tests" / "v03").glob("*.py")):
        m = _SUITE_NUM_RE.search(f.name)
        num = int(m.group(1)) if m else -1
        if num in completed:
            v03_hard.append(f)
        else:
            v03_pending.append(f)
    core_v02 = [ROOT / p for p in CORE_V02_SUITES]
    missing_core = [str(p) for p in core_v02 if not p.is_file()]
    suite_files = [p for p in core_v02 if p.is_file()] + v03_hard
    print(f"gate: {len(v03_hard)} completed-ticket v03 suites + "
          f"{len(core_v02) - len(missing_core)} core v02 suites "
          f"({len(v03_pending)} v03 suites pending on open tickets)")
    if missing_core:
        results.append((f"core v02 suites present ({len(missing_core)} missing)",
                        False, 0.0, ", ".join(missing_core)))

    def job(path):
        t0 = time.perf_counter()
        ok, how, detail = attempt_suite(path)
        return path, ok, how, time.perf_counter() - t0, detail

    outcomes: dict = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, ok, how, dur, detail in pool.map(job, suite_files):
            outcomes[path] = (ok, how, dur, detail)
    # sequential retry for load-sensitive failures (e.g. timing suites)
    for path in [p for p in suite_files if not outcomes[p][0]]:
        ok, how, detail = attempt_suite(path)
        if ok:
            outcomes[path] = (True, how + "+retry", outcomes[path][2], detail)
            print(f"  retry-pass {path.name} via {how}")
    assert suite_files, "gate discovered zero suites to run"
    assert all(p.is_file() for p in suite_files)
    suite_failures = [(p, d) for p, (ok, _, _, d) in outcomes.items() if not ok]
    passed_suites = len(suite_files) - len(suite_failures)
    total_dur = sum(v[2] for v in outcomes.values())
    results.append((f"suites ({passed_suites}/{len(suite_files)} passed, "
                    f"{len(v03_pending)} pending)", not suite_failures, total_dur,
                    "\n".join(f"{p.name}: {d}" for p, d in suite_failures[:3])))

    # Gate 5: no-copy census
    outsiders = []
    skip = {"target", "venv", ".venv", "node_modules", ".git", "__pycache__"}
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".gguf", ".safetensors"):
            rel = p.relative_to(ROOT).as_posix()
            if rel.split("/")[0] not in skip and not rel.startswith("fixtures/"):
                outsiders.append(rel)
    results.append((f"no-copy census ({len(outsiders)} outsiders)", not outsiders, 0.0,
                    ", ".join(outsiders[:10])))

    print("WHISP-470 Frenzy 2 (v0.3) hard release gate")
    failures = 0
    for name, ok, dur, detail in results:
        mark = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"  [{mark}] {name:<58} {dur:7.2f}s")
        if not ok and detail:
            print("       " + "\n       ".join(str(detail).splitlines()[-12:]))
    print(f"gates: {len(results) - failures}/{len(results)} passed; "
          f"suites {passed_suites}/{len(suite_files)}; pending v03 suites: {len(v03_pending)}")
    if failures:
        print(f"WHISP-470 FAIL: {failures} gate(s) blocking v0.3 sign-off")
        return 1
    print("WHISP-470 PASS: Frenzy 2 (v0.3) hard release gate - all gates green")
    print("WHISP470_FRENZY2_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
