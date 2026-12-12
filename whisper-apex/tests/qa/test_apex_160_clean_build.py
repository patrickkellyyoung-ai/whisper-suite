"""APEX-160: fresh-checkout clean-build QA.

Simulates a fresh checkout by copying only source-controlled inputs
(one ``apex`` package, tests, fixtures, plans, scripts — no state DBs, no
caches, no build artifacts) into a clean temp directory, then proves the
copy builds and runs on its own:

* every copied Python file byte-compiles,
* the package imports and the Day-0 contracts + lifecycle store work
  against a brand-new database inside the copy,
* the lifecycle and contract smoke tests pass *in the copy* (subprocess,
  cwd = copy, so no original-tree state can leak in).

Nothing in the original tree is read by the subprocesses except the copy
itself; the census assertions prove no generated state came along.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
IGNORE_NAMES = {".git", "__pycache__", ".pytest_cache", "venv", "target",
                ".apex_snapshots", "state", "node_modules"}
IGNORE_SUFFIXES = {".db", ".db-wal", ".db-shm", ".pyc"}


def _clean_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "fresh-checkout"
    dest.mkdir()

    def ignore(dirpath, names):
        return [n for n in names
                if n in IGNORE_NAMES or Path(n).suffix in IGNORE_SUFFIXES
                or n.endswith(".db-wal") or n.endswith(".db-shm")]

    for item in ("apex", "tests", "fixtures", "plans", "scripts"):
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, dest / item, ignore=ignore)
    return dest


@pytest.fixture(scope="module")
def clean_checkout(tmp_path_factory):
    dest = _clean_copy(tmp_path_factory.mktemp("fresh"))
    return dest


def test_fresh_copy_has_no_generated_state(clean_checkout):
    names = [p.name for p in clean_checkout.rglob("*") if p.is_file()]
    assert not any(n.endswith((".db", ".db-wal", ".db-shm", ".pyc")) for n in names)
    assert not any("__pycache__" in str(p) for p in clean_checkout.rglob("*"))
    assert (clean_checkout / "apex" / "contracts.py").is_file()
    assert (clean_checkout / "apex" / "runtime" / "lifecycle.py").is_file()


def test_every_python_file_byte_compiles(clean_checkout):
    # tests/fixtures holds deliberately broken syntax samples for other
    # suites (syntax_check/bad.py) — those are test data, not build inputs.
    files = [f for f in sorted(clean_checkout.rglob("*.py"))
             if "tests/fixtures" not in f.as_posix()]
    assert len(files) >= 20
    for f in files:
        compile(f.read_bytes(), str(f), "exec")  # raises SyntaxError on bad syntax


def test_imports_and_store_work_in_clean_copy(clean_checkout):
    code = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from apex.contracts import AgentState\n"
        "from apex.runtime.lifecycle import AgentLifecycleStore\n"
        "from pathlib import Path\n"
        "s = AgentLifecycleStore(Path(r'%s') / 'fresh.db')\n"
        "r = s.create_agent('clean-agent')\n"
        "s.mark_ready(r.agent_id); s.start_planning(r.agent_id)\n"
        "assert s.get_agent(r.agent_id).state.value == 'PLANNING'\n"
        "print('CLEAN_BUILD_IMPORT_OK')\n"
    ) % (str(clean_checkout), str(clean_checkout))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(clean_checkout),
                          capture_output=True, text=True, timeout=120,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "CLEAN_BUILD_IMPORT_OK" in proc.stdout
    assert (clean_checkout / "fresh.db").is_file()  # created by the run, inside the copy


def test_contract_and_lifecycle_smoke_tests_pass_in_copy(clean_checkout):
    for target in ("tests/test_day0_contracts.py", "tests/test_apex_001_lifecycle.py"):
        proc = subprocess.run([sys.executable, "-m", "pytest", target, "-q"],
                              cwd=str(clean_checkout), capture_output=True, text=True,
                              timeout=600, stdin=subprocess.DEVNULL,
                              env={**__import__("os").environ, "PYTHONPATH": str(clean_checkout)})
        assert proc.returncode == 0, (target, (proc.stdout + proc.stderr)[-2500:])


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: fresh checkout byte-compiles, imports, and passes smoke tests with zero carried state")
        print("APEX-160 PASS: fresh-checkout clean-build QA")
    raise SystemExit(rc)
