"""ATLAS3-126-R2 tests: ragged prefill+decode scheduler (real assertions)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.perf.ragged_scheduler import DECODE, PREFILL, RaggedScheduler, Request  # noqa: E402

PASS_TOKEN = "RAGGED SCHEDULER PASS"


def test_single_request_exact_schedule():
    s = RaggedScheduler(max_batch_tokens=8, max_seqs=4)
    s.submit(Request("a", prompt_len=5, max_new_tokens=3))
    batches = s.run_to_completion()
    # step1: prefill 5 tokens (produces token 1); step2: decode; step3: decode
    assert [b.total_tokens for b in batches] == [5, 1, 1]
    assert batches[0].entries[0].phase == PREFILL
    assert [e.phase for e in batches[1].entries] == [DECODE]
    assert batches[1].entries[0].start == 5 and batches[2].entries[0].start == 6
    assert s.finished["a"].generated == 3 and s.idle


def test_long_prompt_is_chunked_across_steps():
    s = RaggedScheduler(max_batch_tokens=4, max_seqs=2)
    s.submit(Request("long", prompt_len=10, max_new_tokens=1))
    batches = s.run_to_completion()
    chunks = [(e.start, e.n_tokens) for b in batches for e in b.entries if e.phase == PREFILL]
    assert chunks == [(0, 4), (4, 4), (8, 2)]
    assert s.finished["long"].generated == 1


def test_decode_has_priority_over_new_prefill():
    s = RaggedScheduler(max_batch_tokens=4, max_seqs=4)
    s.submit(Request("d", prompt_len=2, max_new_tokens=5))
    s.commit(s.step())                      # d prefilled, first token out
    s.submit(Request("p", prompt_len=10, max_new_tokens=1))
    b = s.step()
    phases = {e.req_id: e.phase for e in b.entries}
    assert phases["d"] == DECODE           # decoder scheduled first
    assert phases["p"] == PREFILL
    assert b.total_tokens == 4             # 1 decode + 3 prefill, budget exact
    assert b.entries[0].req_id == "d"


def test_cu_seqlens_layout_matches_entries():
    s = RaggedScheduler(max_batch_tokens=16, max_seqs=8)
    for i, n in enumerate([3, 5, 2]):
        s.submit(Request(f"r{i}", prompt_len=n, max_new_tokens=1))
    b = s.step()
    assert b.cu_seqlens == [0, 3, 8, 10]
    assert b.num_seqs == 3 and b.total_tokens == 10


def test_kv_slot_limit_queues_extra_requests():
    s = RaggedScheduler(max_batch_tokens=100, max_seqs=2)
    for i in range(4):
        s.submit(Request(f"q{i}", prompt_len=1, max_new_tokens=2))
    b = s.step()
    assert b.num_seqs == 2
    assert len(s.waiting) == 2
    batches = s.run_to_completion()
    assert all(b.num_seqs <= 2 for b in batches)
    assert set(s.finished) == {"q0", "q1", "q2", "q3"}


def test_token_budget_never_exceeded_under_load():
    s = RaggedScheduler(max_batch_tokens=7, max_seqs=3)
    lens = [13, 2, 9, 1, 6, 4]
    for i, n in enumerate(lens):
        s.submit(Request(f"w{i}", prompt_len=n, max_new_tokens=3))
    batches = s.run_to_completion()
    assert all(b.total_tokens <= 7 for b in batches)
    assert all(b.num_seqs <= 3 for b in batches)
    assert len(s.finished) == len(lens)
    for r in s.finished.values():
        assert r.prefilled == r.prompt_len and r.generated == 3


def test_total_work_is_conserved():
    s = RaggedScheduler(max_batch_tokens=5, max_seqs=4)
    specs = [(6, 4), (3, 2), (8, 1)]
    for i, (p, g) in enumerate(specs):
        s.submit(Request(f"c{i}", prompt_len=p, max_new_tokens=g))
    batches = s.run_to_completion()
    prefill_tokens = sum(e.n_tokens for b in batches for e in b.entries if e.phase == PREFILL)
    decode_tokens = sum(e.n_tokens for b in batches for e in b.entries if e.phase == DECODE)
    assert prefill_tokens == sum(p for p, _ in specs)
    # first output token comes from the last prefill chunk, so decodes = gen - 1
    assert decode_tokens == sum(g - 1 for _, g in specs)


def test_max_new_tokens_one_finishes_at_prefill():
    s = RaggedScheduler(max_batch_tokens=10, max_seqs=2)
    s.submit(Request("one", prompt_len=4, max_new_tokens=1))
    batches = s.run_to_completion()
    assert len(batches) == 1
    assert s.finished["one"].finished


def test_duplicate_id_rejected():
    s = RaggedScheduler(max_batch_tokens=4, max_seqs=2)
    s.submit(Request("x", prompt_len=1, max_new_tokens=1))
    try:
        s.submit(Request("x", prompt_len=1, max_new_tokens=1))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate id must be rejected")


def test_invalid_request_and_config_rejected():
    for bad in [lambda: Request("z", prompt_len=0, max_new_tokens=1),
                lambda: Request("z", prompt_len=1, max_new_tokens=0),
                lambda: RaggedScheduler(max_batch_tokens=0, max_seqs=1)]:
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("invalid input must raise ValueError")


def test_commit_rejects_stale_batch():
    s = RaggedScheduler(max_batch_tokens=8, max_seqs=2)
    s.submit(Request("s", prompt_len=2, max_new_tokens=4))
    b1 = s.step()
    s.commit(b1)
    try:
        s.commit(b1)  # replaying the same batch must be rejected
    except (ValueError, KeyError):
        pass
    else:
        raise AssertionError("stale batch commit must raise")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERR  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    if failed:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
