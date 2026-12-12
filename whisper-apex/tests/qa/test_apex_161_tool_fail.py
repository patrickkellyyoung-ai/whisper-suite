"""APEX-161: tool failure recovery QA.

Injects failures into each recovery-capable subsystem and proves the
system recovers instead of wedging: terminal timeouts and blocked
commands, MCP tool exceptions + revocation, provider fallback after
primary failure, filesystem rollback on task exception, queue
fail/retry, lifecycle fail/retry, and speculative decoding surviving a
crashing draft model (lossless target-only fallback step).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ATLAS_ROOT = ROOT.parent / "whisper_atlas"
for _p in (str(ROOT), str(ROOT / "tests"), str(ATLAS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from apex.contracts import AgentState, ChatMessage  # noqa: E402
from apex.planning.task_queue import PersistentTaskQueue  # noqa: E402
from apex.providers.fallback import ProviderEndpoint, ProviderFallbackExecutor  # noqa: E402
from apex.runtime.lifecycle import AgentLifecycleStore  # noqa: E402
from apex.tools.fs_rollback import RollbackManager  # noqa: E402
from apex.tools.mcp_audit import MCPAuditStore, MCPGateway, PermissionDeniedError  # noqa: E402
from apex.tools.terminal_runner import (  # noqa: E402
    ControlledTerminalRunner,
    TerminalTimeout,
)

VOCAB = 16


def _one_hot(tok):
    row = [0.0] * VOCAB
    row[tok] = 10.0
    return row


def test_terminal_timeout_then_recovery(tmp_path):
    runner = ControlledTerminalRunner(tmp_path / "ws")
    with pytest.raises(TerminalTimeout):
        runner.python("import time; time.sleep(5)", timeout=0.3)
    # Runner still usable afterwards, workspace intact.
    r = runner.python("print('recovered')")
    assert r.ok and "recovered" in r.stdout


def test_terminal_nonzero_exit_does_not_wedge(tmp_path):
    runner = ControlledTerminalRunner(tmp_path / "ws")
    bad = runner.python("raise SystemExit(7)")
    assert bad.exit_code == 7
    good = runner.python("print(42)")
    assert good.ok and good.stdout.strip() == "42"


def test_mcp_tool_error_audited_then_gateway_recovers(tmp_path):
    store = MCPAuditStore(tmp_path / "mcp.db")
    gw = MCPGateway(store)
    gw.register_tool("flaky", lambda: (_ for _ in ()).throw(RuntimeError("kaboom")))
    gw.register_tool("echo", lambda text="": text)
    store.create_grant("g", "alice", ["flaky", "echo"])
    with pytest.raises(RuntimeError, match="kaboom"):
        gw.call("g", "flaky")
    assert gw.call("g", "echo", {"text": "still alive"}).ok
    assert [r.outcome for r in store.query()] == ["error", "success"]
    store.revoke("g", "post-incident")
    with pytest.raises(PermissionDeniedError):
        gw.call("g", "echo", {"text": "x"})
    assert store.query(outcome="blocked") and store.query(outcome="blocked")[0].detail
    store.close()


class _FakeProvider:
    name = "fake"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def list_models(self):
        return [{"id": "m"}]

    def capabilities(self, model):
        from apex.contracts import ProviderCapabilities
        return ProviderCapabilities()

    def generate(self, model, messages, *, tools=None, temperature=0.2, max_tokens=1024):
        self.calls += 1
        if self.fail:
            raise RuntimeError("primary down")
        from apex.contracts import GenerationResponse
        return GenerationResponse(content="recovered-answer", model=model, provider=self.name)

    def stream(self, model, messages, **kw):
        yield "recovered-answer"


def test_provider_fallback_recovers_from_primary_failure():
    ex = ProviderFallbackExecutor([
        ProviderEndpoint("primary", _FakeProvider(fail=True), "m", True, 1),
        ProviderEndpoint("backup", _FakeProvider(), "m", True, 2),
    ])
    result = ex.generate([ChatMessage("user", "hi")])
    assert result.provider == "backup" and result.response.content == "recovered-answer"
    assert [a.outcome for a in result.attempts] == ["error", "success"]


def test_fs_rollback_recovers_after_task_exception(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    target = work / "main.py"
    target.write_text("v1\n")
    mgr = RollbackManager(work, snapshot_dir=tmp_path / "snaps")
    with pytest.raises(RuntimeError):
        with mgr.task("repair"):
            mgr.record("repair", "main.py")
            target.write_text("half-written garbage")
            raise RuntimeError("repair crashed")
    assert target.read_text() == "v1\n"
    # Manager reusable for a fresh successful task.
    with mgr.task("repair2"):
        mgr.record("repair2", "main.py")
        target.write_text("v2\n")
    assert target.read_text() == "v2\n"


def test_queue_fail_retry_then_complete(tmp_path):
    with PersistentTaskQueue(tmp_path / "q.db") as q:
        t = q.enqueue("flaky-job", max_attempts=2)
        q.claim_next("w1")
        assert q.fail(t.task_id, "attempt 1 died").status == "pending"
        again = q.claim_next("w2")
        assert again.task_id == t.task_id and again.attempts == 2
        assert q.complete(t.task_id, result="recovered").status == "completed"


def test_lifecycle_fail_retry_recovery(tmp_path):
    with AgentLifecycleStore(tmp_path / "life.db") as store:
        rec = store.create_agent("worker")
        store.mark_ready(rec.agent_id)
        store.start_planning(rec.agent_id)
        store.start_execution(rec.agent_id)
        store.fail(rec.agent_id, "tool exploded")
        store.retry(rec.agent_id)
        assert store.get_agent(rec.agent_id).state is AgentState.READY
        store.start_planning(rec.agent_id)
        store.start_execution(rec.agent_id)
        assert store.complete(rec.agent_id).state is AgentState.COMPLETED


def test_speculative_draft_crash_falls_back_losslessly():
    from atlas.decode.speculative import SpeculativeDecoder
    table = [(i + 1) % VOCAB for i in range(VOCAB)]

    class Target:
        def logits(self, ids):
            return [_one_hot(table[p]) for p in ids]

    class CrashingDraft:
        calls = 0

        def propose(self, ids, gamma):
            type(self).calls += 1
            raise RuntimeError("draft crashed")

    dec = SpeculativeDecoder(CrashingDraft(), Target(), gamma=4)
    out, stats = dec.decode([3], 6)
    want, cur = [], 3
    for _ in range(6):
        cur = table[cur]
        want.append(cur)
    assert out == want  # still lossless
    assert stats.draft_failures == 6 and stats.target_calls == 6


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: every injected tool failure recovers without wedging or false success")
        print("APEX-161 PASS: tool failure recovery QA")
    raise SystemExit(rc)
