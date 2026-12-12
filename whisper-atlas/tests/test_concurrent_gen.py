"""ATLAS-161: concurrent multi-client isolation.

Four clients submit different prompts at the same time through ``RequestScheduler`` (ATLAS-157) to one
shared real model (``TorchCudaModel`` on the CUDA device).  Every response must equal what that same
prompt produces when run alone, and must never contain another client's tokens.  A deliberately
cross-talking "server" is run through the same checks as a negative control, so the assertions are
proven able to fail.

Run: python tests/test_concurrent_gen.py   (prints "ATLAS-161 PASS")
"""
from __future__ import annotations

import json
import random
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.engine.scheduler import RequestScheduler  # noqa: E402
from atlas.sampling.topk import sample_top_k  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
REF = json.loads((GOLDEN / "reference_outputs.json").read_text(encoding="utf-8"))
HAS_CUDA = torch.cuda.is_available()
N_NEW = 10
PROMPTS = {
    "alice": REF["prompt_ids"],
    "bob": [7, 7, 7],
    "carol": [200, 100, 50, 25, 12, 6],
    "dave": [9],
}


def greedy(lg):
    return max(range(len(lg)), key=lambda i: (lg[i], -i))


def run_request(model, prompt, n, sampler, token=None):
    """One client's generation; everything it touches is local to this call."""
    ids, out = list(prompt), []
    for _ in range(n):
        if token is not None:
            token.check()
        logits = model.forward(ids)[-1].float().cpu().tolist()
        nxt = sampler(logits)
        out.append(nxt)
        ids.append(nxt)
    return out


class LeakyServer:
    """Negative control: keeps ONE shared token buffer for all clients (classic cross-talk bug)."""

    def __init__(self, model):
        self.model, self.shared_ids, self.lock = model, [], threading.Lock()

    def generate(self, prompt, n):
        with self.lock:
            self.shared_ids.extend(prompt)
        out = []
        for _ in range(n):
            with self.lock:
                ids = list(self.shared_ids)
            nxt = greedy(self.model.forward(ids)[-1].float().cpu().tolist())
            with self.lock:
                self.shared_ids.append(nxt)
            out.append(nxt)
        return out


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class Concurrent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas.backends.torch_cuda_model import TorchCudaModel
        cls.src = open_tensor_source(GOLDEN / "single_safetensors")
        cls.model = TorchCudaModel.from_source(cls.src, device="cuda:0")
        cls.solo = {k: run_request(cls.model, p, N_NEW, greedy) for k, p in PROMPTS.items()}

    @classmethod
    def tearDownClass(cls):
        del cls.model
        cls.src.close()
        torch.cuda.empty_cache()

    def test_baseline_outputs_are_distinct_per_prompt(self):
        outs = [tuple(v) for v in self.solo.values()]
        self.assertEqual(len(set(outs)), 4, "prompts must give different outputs or isolation could not be observed")
        self.assertEqual(self.solo["alice"][:8], REF["expected_greedy_next_8"])

    def test_four_concurrent_prompts_each_get_their_own_response(self):
        with RequestScheduler(max_concurrency=4) as s:
            hs = {k: s.submit(lambda tok, p=p: run_request(self.model, p, N_NEW, greedy, tok), label=k)
                  for k, p in PROMPTS.items()}
            got = {k: h.result(60) for k, h in hs.items()}
        for k in PROMPTS:
            self.assertEqual(got[k], self.solo[k], f"{k}'s response does not match its own prompt")
        self.assertEqual(len({h.session_id for h in hs.values()}), 4)

    def test_many_rounds_with_barrier_start_zero_crosstalk(self):
        mismatches = []
        for rnd in range(25):
            barrier = threading.Barrier(4)
            res: dict[str, list[int]] = {}

            def client(name, prompt):
                barrier.wait()  # all four hit the model at the same instant
                res[name] = run_request(self.model, prompt, N_NEW, greedy)
            order = list(PROMPTS.items()); random.Random(rnd).shuffle(order)
            ts = [threading.Thread(target=client, args=kv) for kv in order]
            [t.start() for t in ts]; [t.join(60) for t in ts]
            for k in PROMPTS:
                if res.get(k) != self.solo[k]:
                    mismatches.append((rnd, k))
        self.assertEqual(mismatches, [])

    def test_concurrent_seeded_sampling_each_client_matches_its_solo_seeded_run(self):
        def sampler(seed):
            rng = random.Random(seed)
            return lambda lg: sample_top_k(lg, k=20, temperature=1.0, rng=rng)
        seeds = {k: 1000 + i for i, k in enumerate(PROMPTS)}
        solo = {k: run_request(self.model, PROMPTS[k], N_NEW, sampler(seeds[k])) for k in PROMPTS}
        with RequestScheduler(max_concurrency=4) as s:
            hs = {k: s.submit(lambda tok, k=k: run_request(self.model, PROMPTS[k], N_NEW, sampler(seeds[k]), tok)) for k in PROMPTS}
            got = {k: h.result(60) for k, h in hs.items()}
        self.assertEqual(got, solo)

    def test_no_foreign_tokens_in_a_response_when_run_with_distinct_markers(self):
        # the prompt itself is echoed first by this wrapper: a response must start with ITS prompt only
        def tagged(name):
            def fn(tok):
                return name, PROMPTS[name], run_request(self.model, PROMPTS[name], N_NEW, greedy, tok)
            return fn
        with RequestScheduler(max_concurrency=4) as s:
            hs = [s.submit(tagged(n)) for n in PROMPTS for _ in range(3)]  # 12 requests, 4 at a time
            for h in hs:
                name, prompt, out = h.result(60)
                self.assertEqual(prompt, PROMPTS[name])
                self.assertEqual(out, self.solo[name])
        self.assertGreaterEqual(s.stats()["peak_running"], 2)  # genuinely ran in parallel

    def test_cancelling_one_client_does_not_disturb_the_other_three(self):
        gate = threading.Event()

        def victim(tok):
            gate.set()
            return run_request(self.model, PROMPTS["dave"], 10_000, greedy, tok)  # would run "forever"
        with RequestScheduler(max_concurrency=4) as s:
            v = s.submit(victim)
            others = {k: s.submit(lambda tok, p=PROMPTS[k]: run_request(self.model, p, N_NEW, greedy, tok))
                      for k in ("alice", "bob", "carol")}
            gate.wait(10)
            v.cancel("client hung up")
            for k, h in others.items():
                self.assertEqual(h.result(60), self.solo[k])
            with self.assertRaises(Exception) as cm:
                v.result(60)
            self.assertEqual(type(cm.exception).__name__, "CancelledError")

    def test_negative_control_leaky_server_is_detected(self):
        leaky = LeakyServer(self.model)
        res: dict[str, list[int]] = {}
        barrier = threading.Barrier(4)

        def client(name):
            barrier.wait()
            res[name] = leaky.generate(PROMPTS[name], N_NEW)
        ts = [threading.Thread(target=client, args=(k,)) for k in PROMPTS]
        [t.start() for t in ts]; [t.join(60) for t in ts]
        wrong = [k for k in PROMPTS if res.get(k) != self.solo[k]]
        self.assertGreaterEqual(len(wrong), 1, "the cross-talk checks failed to detect a shared-buffer server")


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not res.wasSuccessful() or res.skipped:
        print("ATLAS-161 FAIL" if not res.wasSuccessful() else "ATLAS-161 SKIPPED (no CUDA): not a pass")
        return 1
    print(f"ATLAS-161 PASS ({res.testsRun} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
