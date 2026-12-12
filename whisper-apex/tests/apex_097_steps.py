"""Shared step plan for APEX-097 tests (imported by the pytest module AND by the hard-kill child process)."""
import os

from apex.runtime.resume import Step


def expected_acc(n: int) -> int:
    return sum(i * i for i in range(n))


def make_steps(n: int, log_path=None, fail=None, extra=None):
    """n deterministic steps s0..s{n-1}; step i returns {"i": i, "acc": sum of squares 0..i}.

    Every execution appends ``step:attempt:idempotency_key`` to ``log_path`` (fsynced) - an independent witness of
    exactly how many times each handler really ran. ``fail`` maps step id -> callable(ctx) that may raise first.
    """
    fail = fail or {}

    def mk(i):
        sid = f"s{i}"

        def fn(ctx):
            if log_path:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"{ctx.step_id}:{ctx.attempt}:{ctx.idempotency_key}\n")
                    f.flush()
                    os.fsync(f.fileno())
            if sid in fail:
                fail[sid](ctx)
            prev = ctx.results[f"s{i - 1}"]["acc"] if i else 0
            ctx.state["last"] = sid
            ctx.state["seen"] = ctx.state.get("seen", 0) + 1
            return {"i": i, "acc": prev + i * i}

        return Step(sid, fn)

    steps = [mk(i) for i in range(n)]
    if extra:
        steps.extend(extra)
    return steps


def read_log(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]
