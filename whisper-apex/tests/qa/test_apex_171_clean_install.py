"""APEX-171: clean-room installation qualification.

Installs the ``apex`` package into an isolated prefix (fresh copy, no
state, no caches), then qualifies the *installed* copy from a foreign
working directory with a path that cannot see the source tree:

* installed package imports bind to the prefix (``apex.__file__`` check),
* an end-to-end mini workflow runs (lifecycle + task queue + fallback),
* the source tree is byte-identical afterwards (install is read-only),
* reinstalling is idempotent (identical manifest hashes),
* removing a module from the installed copy breaks the import —
  proving the subprocess really binds to the copy, not the repo.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "apex"


def _install(dest: Path) -> tuple[Path, dict[str, str]]:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(PKG, dest / "apex",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    manifest = {}
    for p in sorted((dest / "apex").rglob("*.py")):
        manifest[p.relative_to(dest).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    record = {"files": manifest, "count": len(manifest)}
    (dest / "INSTALL_MANIFEST.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    return dest, manifest


def _run_isolated(prefix: Path, cwd: Path, code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(prefix)
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=300,
                          stdin=subprocess.DEVNULL)


WORKFLOW = r"""
import apex
from pathlib import Path
assert apex.__file__.startswith(r'%PREFIX%'), apex.__file__
from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities
from apex.runtime.lifecycle import AgentLifecycleStore
from apex.planning.task_queue import PersistentTaskQueue
from apex.providers.fallback import ProviderEndpoint, ProviderFallbackExecutor

life = AgentLifecycleStore(Path("life.db"))
rec = life.create_agent("qual-agent")
life.mark_ready(rec.agent_id); life.start_planning(rec.agent_id); life.start_execution(rec.agent_id)
q = PersistentTaskQueue(Path("queue.db"))
t = q.enqueue("qual-job", payload={"required_tools": ["search"]})
claimed = q.claim_next("qual-worker")
assert claimed.task_id == t.task_id
q.complete(t.task_id, result="done")

class P:
    name = "qual"
    def list_models(self): return [{"id": "m"}]
    def capabilities(self, model): return ProviderCapabilities()
    def generate(self, model, messages, **kw):
        return GenerationResponse(content="qualified", model=model, provider="qual")
    def stream(self, model, messages, **kw):
        yield "qualified"

ex = ProviderFallbackExecutor([ProviderEndpoint("qual", P(), "m", True, 1)])
res = ex.generate([ChatMessage("user", "ping")])
assert res.response.content == "qualified"
print("CLEAN_INSTALL_QUALIFIED")
"""


def test_isolated_install_imports_and_runs_workflow(tmp_path):
    prefix, _manifest = _install(tmp_path / "site-packages")
    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    proc = _run_isolated(prefix, workdir,
                         WORKFLOW.replace("%PREFIX%", str(prefix)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "CLEAN_INSTALL_QUALIFIED" in proc.stdout
    assert (workdir / "life.db").is_file() and (workdir / "queue.db").is_file()


def test_source_tree_untouched_by_install_and_run(tmp_path):
    def digest_tree():
        out = {}
        for p in PKG.rglob("*.py"):
            if "__pycache__" not in p.parts:
                out[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return out

    before = digest_tree()
    prefix, _manifest = _install(tmp_path / "site-packages")
    workdir = tmp_path / "elsewhere2"
    workdir.mkdir()
    _run_isolated(prefix, workdir, WORKFLOW.replace("%PREFIX%", str(prefix)))
    assert digest_tree() == before


def test_reinstall_is_idempotent_manifest(tmp_path):
    _d1, m1 = _install(tmp_path / "site-packages")
    _d2, m2 = _install(tmp_path / "site-packages")
    assert m1 == m2 and len(m1) >= 20


def test_missing_module_breaks_isolated_import(tmp_path):
    prefix, _manifest = _install(tmp_path / "site-packages")
    (prefix / "apex" / "runtime" / "lifecycle.py").unlink()
    workdir = tmp_path / "elsewhere3"
    workdir.mkdir()
    proc = _run_isolated(prefix, workdir,
                         "from apex.runtime.lifecycle import AgentLifecycleStore\n")
    assert proc.returncode != 0  # proves the subprocess binds to the copy
    assert "lifecycle" in proc.stderr


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: isolated install imports, runs end-to-end, source tree untouched, reinstall idempotent")
        print("APEX-171 PASS: clean-room installation qualification")
    raise SystemExit(rc)
