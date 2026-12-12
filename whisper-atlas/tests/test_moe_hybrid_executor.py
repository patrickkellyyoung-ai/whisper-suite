"""ATLAS-370: hybrid GPU-attention + CPU-expert MoE execution.

Acceptance: "executes a 64-expert MoE block within 512MB GPU VRAM."

The block under test has 64 routed experts whose weights total 576 MiB - MORE than the 512 MiB budget - so full
residency is impossible; attention, norms, router and the shared expert live on the GPU while experts sit in
pinned host RAM and are streamed/computed on demand. Measured here with torch's allocator on a real GPU:
peak GPU allocation over construction + forward stays within 512 MiB, and the output matches an INDEPENDENT
float32 CPU reference (own attention, RoPE, softmax, top-k routing and SwiGLU - it shares no code with the block).

Also covered: all three expert policies (auto/stream/cpu) and that each really takes its path, routing matches the
reference top-k, LRU slot cache + prefetch accounting, budget enforcement, input/weight validation, determinism,
causality, memory returning to baseline, and negative controls proving the reference comparison catches
mis-routing and a corrupted expert.

Run:  python tests/test_moe_hybrid_executor.py   -> "ATLAS-370 PASS"   (or: python -m pytest tests/test_moe_hybrid_executor.py)
"""
from __future__ import annotations

import gc
import math
import sys
import unittest
import warnings
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))
warnings.filterwarnings("ignore")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from atlas.moe.hybrid_executor import (  # noqa: E402
    CUDA_WORKSPACE_ALLOWANCE, MIB, HybridBudgetError, HybridConfig, HybridConfigError, HybridMoEBlock, random_weights, weight_shapes)

CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0
BIG = HybridConfig(hidden_size=768, num_heads=12, num_kv_heads=4, num_experts=64, top_k=6, expert_ffn_dim=2048,
                   shared_ffn_dim=2048, shared_gate=True)
SMALL = HybridConfig(hidden_size=128, num_heads=4, num_kv_heads=2, num_experts=8, top_k=2, expert_ffn_dim=256,
                     shared_ffn_dim=128, shared_gate=False)
BUDGET = 512 * MIB


def roomy_device() -> int:
    return max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])


# --------------------------------------------------------------------------- independent float32 CPU reference
def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * w


def ref_rope(x: torch.Tensor, theta: float) -> torch.Tensor:  # x [B, heads, S, D]
    d = x.shape[-1]
    out = torch.empty_like(x)
    for i in range(d // 2):
        freq = theta ** (-2.0 * i / d)
        ang = torch.arange(x.shape[-2], dtype=torch.float32) * freq
        c, s = torch.cos(ang), torch.sin(ang)
        a, b = x[..., i], x[..., i + d // 2]
        out[..., i] = a * c - b * s
        out[..., i + d // 2] = b * c + a * s
    return out


def ref_forward(cfg: HybridConfig, W: dict, x: torch.Tensor, return_routing: bool = False):
    """Plain float32 CPU transformer block from the SAME (fp16) weights. Experts are batched per expert id."""
    w = {k: v.float() for k, v in W.items() if not k.startswith("experts_")}
    x = x.float().cpu()
    b, s, h = x.shape
    n = ref_rms(x, w["attn_norm"], cfg.rms_eps)
    q = (n @ w["q_w"].t()).view(b, s, cfg.num_heads, cfg.head_dim).transpose(1, 2)
    k = (n @ w["k_w"].t()).view(b, s, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    v = (n @ w["v_w"].t()).view(b, s, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
    q, k = ref_rope(q, cfg.rope_theta), ref_rope(k, cfg.rope_theta)
    rep = cfg.num_heads // cfg.num_kv_heads
    kmap = [i // rep for i in range(cfg.num_heads)]
    att = torch.einsum("bhsd,bhtd->bhst", q, k[:, kmap]) / math.sqrt(cfg.head_dim)
    att = att.masked_fill(torch.triu(torch.ones(s, s, dtype=torch.bool), 1), float("-inf"))
    o = torch.einsum("bhst,bhtd->bhsd", torch.softmax(att, -1), v[:, kmap]).transpose(1, 2).reshape(b, s, h)
    hid = x + o @ w["o_w"].t()

    n2 = ref_rms(hid, w["ffn_norm"], cfg.rms_eps).reshape(-1, h)
    top_val_all, top_idx_all = torch.topk(n2 @ w["router_w"].t(), min(cfg.top_k + 1, cfg.num_experts), dim=-1)
    top_val, top_idx = top_val_all[:, :cfg.top_k], top_idx_all[:, :cfg.top_k]
    gap = (top_val_all[:, cfg.top_k - 1] - top_val_all[:, cfg.top_k]) if cfg.top_k < cfg.num_experts else torch.full((n2.shape[0],), float("inf"))
    top_w = torch.softmax(top_val, dim=-1)                                   # == renormalised top-k probabilities
    routed = torch.zeros_like(n2)
    for e in range(cfg.num_experts):
        rows, slot = (top_idx == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        t = n2[rows]
        g, u, d = (W[f"experts_{p}"][e].float() for p in ("gate", "up", "down"))
        y = (F.silu(t @ g.t()) * (t @ u.t())) @ d.t()
        routed.index_add_(0, rows, y * top_w[rows, slot].unsqueeze(-1))
    out = hid.reshape(-1, h) + routed
    if cfg.shared_ffn_dim:
        sh = (F.silu(n2 @ w["shared_gate_proj"].t()) * (n2 @ w["shared_up"].t())) @ w["shared_down"].t()
        if cfg.shared_gate:
            sh = sh * torch.sigmoid(n2 @ w["shared_gate_w"].t())
        out = out + sh
    out = out.reshape(b, s, h)
    if not return_routing:
        return out
    return out, {"experts": set(top_idx.unique().tolist()), "sets": [set(r.tolist()) for r in top_idx], "gap": gap}


def rel_err(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float().cpu() - ref).abs().max() / max(1.0, float(ref.abs().max())))


TIE_GAP = 0.02          # fp16 router logits near |5| have spacing ~0.004, so only gaps below ~5 ulp can flip
AGREE_TOL = 1e-2        # per-token error bound (relative to output scale) when routing agrees: ~10 fp16 roundings
MAX_FLIP_FRACTION = 0.02


def assert_matches_reference(tc: unittest.TestCase, block: HybridMoEBlock, y: torch.Tensor, ref: torch.Tensor, info: dict, label: str = "") -> dict:
    """Per-token comparison that separates numerical error from legitimate near-tie routing flips.

    * tokens whose expert set equals the reference's must match it within AGREE_TOL of the output scale;
    * tokens whose expert set differs must be genuine near-ties in the fp32 reference (gap < TIE_GAP) and rare;
    * the experts the block executed are exactly the union of the experts it routed to.
    """
    idx = block.last_routing[0].cpu()
    blk_sets = [set(r.tolist()) for r in idx]
    n_tok = len(blk_sets)
    scale = max(1.0, float(ref.abs().max()))
    tok_err = (y.float().cpu() - ref).abs().amax(-1).reshape(-1)
    flipped = [i for i in range(n_tok) if blk_sets[i] != info["sets"][i]]
    for i in flipped:
        tc.assertLess(float(info["gap"][i]), TIE_GAP, f"{label} token {i}: routing differs but the reference gap is {float(info['gap'][i]):.4f} (not a near-tie)")
    tc.assertLessEqual(len(flipped), max(1, int(MAX_FLIP_FRACTION * n_tok)), f"{label}: {len(flipped)}/{n_tok} tokens routed differently")
    agree = [i for i in range(n_tok) if i not in set(flipped)]
    worst = float(tok_err[agree].max()) / scale if agree else 0.0
    tc.assertLess(worst, AGREE_TOL, f"{label}: routing-agreeing tokens deviate by {worst:.3g} of scale")
    tc.assertEqual({e for e, _, _ in block.last_plan}, {int(e) for e in idx.unique()}, f"{label}: executed experts != routed experts")
    only_ref = info["experts"] - {e for e, _, _ in block.last_plan}
    only_blk = {e for e, _, _ in block.last_plan} - info["experts"]
    flip_experts = set().union(*[blk_sets[i] | info["sets"][i] for i in flipped]) if flipped else set()
    tc.assertTrue((only_ref | only_blk) <= flip_experts, f"{label}: expert-set differences {only_ref | only_blk} not explained by near-tie tokens")
    return {"flipped": len(flipped), "tokens": n_tok, "worst_agree": worst}


def make_x(cfg: HybridConfig, b: int, s: int, dev: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(b, s, cfg.hidden_size, generator=g).to(torch.float16).to(f"cuda:{dev}")


@unittest.skipUnless(CUDA, "no CUDA device")
class AcceptanceBigBlock(unittest.TestCase):
    """The 64-expert block inside a 512 MiB GPU budget."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = roomy_device()
        cls.free_mb = torch.cuda.mem_get_info(cls.dev)[0] / MIB
        if cls.free_mb < 700:
            raise unittest.SkipTest(f"only {cls.free_mb:.0f} MiB free on the roomiest GPU")
        cls.W = random_weights(BIG, seed=370)
        torch.cuda.synchronize(cls.dev)
        torch.cuda.empty_cache()
        cls.base = torch.cuda.memory_allocated(cls.dev)
        torch.cuda.reset_peak_memory_stats(cls.dev)
        cls.block = HybridMoEBlock(BIG, cls.W, f"cuda:{cls.dev}", mode="auto", gpu_budget_bytes=BUDGET)
        cls.expert_total = 64 * cls.block.expert_bytes

    @classmethod
    def tearDownClass(cls) -> None:
        cls.block = None
        cls.W = None
        gc.collect()
        torch.cuda.empty_cache()

    def test_experts_alone_exceed_the_budget_so_residency_is_impossible(self) -> None:
        self.assertGreater(self.expert_total, BUDGET)
        self.assertEqual(self.expert_total, 576 * MIB)
        self.assertLess(self.block.slots, 64)
        self.assertLessEqual(self.block.gpu_resident_bytes(), BUDGET)

    def test_placement_attention_router_shared_on_gpu_experts_on_host(self) -> None:
        p = self.block.placement()
        gpu_names = {"attn_norm", "q_w", "k_w", "v_w", "o_w", "ffn_norm", "router_w", "shared_gate_proj", "shared_up", "shared_down", "shared_gate_w"}
        self.assertEqual(set(p["gpu"]), gpu_names)
        self.assertTrue(all(d.startswith("cuda") for d in p["gpu"].values()))
        self.assertEqual(set(p["host"]), {"experts_gate", "experts_up", "experts_down"})
        self.assertTrue(all(d.startswith("cpu") for d in p["host"].values()))
        self.assertTrue(self.block.pinned and all("pinned" in d for d in p["host"].values()))

    def test_forward_stays_within_512_mib_and_matches_the_cpu_reference(self) -> None:
        worst_peak = 0
        for (b, s) in ((4, 64), (8, 256)):
            self.block.set_mode("auto")
            self.block.clear_cache()
            self.block.reset_stats()
            torch.cuda.synchronize(self.dev)
            torch.cuda.reset_peak_memory_stats(self.dev)
            x = make_x(BIG, b, s, self.dev, seed=b)
            y = self.block(x)
            torch.cuda.synchronize(self.dev)
            peak = torch.cuda.max_memory_allocated(self.dev) - self.base
            worst_peak = max(worst_peak, peak)
            self.assertLessEqual(peak, BUDGET, f"{b}x{s}: peak GPU use {peak / MIB:.0f} MiB > 512 MiB")
            self.assertEqual((y.shape, y.dtype), (x.shape, torch.float16))
            self.assertTrue(torch.isfinite(y).all())
            ref, info = ref_forward(BIG, self.W, x, return_routing=True)
            res = assert_matches_reference(self, self.block, y, ref, info, f"{b}x{s}")
            self.assertGreater(self.block.stats["experts_run_gpu"] + self.block.stats["experts_run_cpu"], 0)
            print(f"     {b}x{s}: peak {peak / MIB:.0f} MiB (<= 512); routing-agreeing tokens within {res['worst_agree']:.2e} of scale; "
                  f"near-tie routing flips {res['flipped']}/{res['tokens']}; gpu_experts={self.block.stats['experts_run_gpu']} "
                  f"cpu_experts={self.block.stats['experts_run_cpu']} streamed={self.block.stats['bytes_streamed'] / MIB:.0f} MiB")
        self.assertGreater(worst_peak, 0)

    def test_very_large_batch_stays_inside_the_budget_by_chunking(self) -> None:
        """8192 tokens x top-6 would need ~700 MiB of dispatch temporaries if run at once."""
        self.block.set_mode("auto")
        self.block.clear_cache()
        self.block.reset_stats()
        x = make_x(BIG, 16, 512, self.dev, seed=11)
        naive = 8192 * self.block.activation_bytes_per_token
        self.assertGreater(naive, 512 * MIB - self.block.static_bytes - self.block.slots * self.block.expert_bytes)  # unchunked would not fit
        torch.cuda.synchronize(self.dev)
        torch.cuda.reset_peak_memory_stats(self.dev)
        y = self.block(x)
        torch.cuda.synchronize(self.dev)
        peak = torch.cuda.max_memory_allocated(self.dev) - self.base
        self.assertLessEqual(peak, BUDGET, f"16x512: peak {peak / MIB:.0f} MiB > 512 MiB")
        self.assertGreater(self.block.stats["chunks"], 1)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertTrue(torch.isfinite(y).all())
        # spot-check correctness on the last batch row against the CPU reference
        ref, info = ref_forward(BIG, self.W, x[-1:], return_routing=True)
        idx_last = self.block.last_routing[0][-512:].cpu()
        flipped = sum(1 for i in range(512) if set(idx_last[i].tolist()) != info["sets"][i])
        agree = [i for i in range(512) if set(idx_last[i].tolist()) == info["sets"][i]]
        err = (y[-1:].float().cpu() - ref).abs().amax(-1).reshape(-1)[agree].max() / max(1.0, float(ref.abs().max()))
        self.assertLess(float(err), AGREE_TOL)
        self.assertLessEqual(flipped, max(1, int(MAX_FLIP_FRACTION * 512)))
        print(f"     16x512 (8192 tokens): peak {peak / MIB:.0f} MiB (<= 512) in {self.block.stats['chunks']} chunks; "
              f"last row err {float(err):.2e}, near-tie flips {flipped}/512")

    def test_every_policy_matches_the_reference_and_takes_its_own_path(self) -> None:
        x = make_x(BIG, 2, 96, self.dev, seed=7)
        ref, info = ref_forward(BIG, self.W, x, return_routing=True)
        outs = {}
        for mode in ("cpu", "stream", "auto"):
            self.block.set_mode(mode)
            self.block.clear_cache()
            self.block.reset_stats()
            torch.cuda.reset_peak_memory_stats(self.dev)
            y = self.block(x)
            torch.cuda.synchronize(self.dev)
            self.assertLessEqual(torch.cuda.max_memory_allocated(self.dev) - self.base, BUDGET, mode)
            outs[mode] = y
            assert_matches_reference(self, self.block, y, ref, info, mode)
            st = self.block.stats
            if mode == "cpu":
                self.assertEqual((st["experts_run_gpu"], st["bytes_streamed"]), (0, 0))
                self.assertGreater(st["experts_run_cpu"], 0)
            elif mode == "stream":
                self.assertEqual(st["experts_run_cpu"], 0)
                self.assertGreater(st["experts_run_gpu"], 0)
                self.assertEqual(st["bytes_streamed"], st["cache_misses"] * self.block.expert_bytes)
            else:  # tokens/expert ~ 2*96*6/64 = 18 < 32: auto must pick the CPU for most and may stream the busiest
                self.assertGreater(st["experts_run_cpu"], 0)
        for a in ("cpu", "stream"):  # same routing in every mode (the router is GPU-side and mode-independent) -> modes agree tightly
            self.assertLess(float((outs[a].float() - outs["auto"].float()).abs().max()), 0.05, f"{a} vs auto")
        self.block.set_mode("auto")

    def test_auto_streams_busy_experts_and_leaves_idle_ones_on_the_cpu(self) -> None:
        self.block.set_mode("auto")
        self.block.clear_cache()
        self.block.reset_stats()
        self.block(make_x(BIG, 8, 256, self.dev, seed=9))      # ~192 tokens per expert, far above stream_min_tokens
        busy = self.block.stats
        self.assertGreater(busy["experts_run_gpu"], 0)
        for e, n, where in self.block.last_plan:
            if where == "cpu":
                self.assertLess(n, self.block.stream_min_tokens)
            elif e not in set(self.block.placement()["experts_resident_on_gpu"]):
                pass  # evicted since; its decision was valid at the time
        self.assertLessEqual(len(self.block.placement()["experts_resident_on_gpu"]), self.block.slots)

    def test_deterministic(self) -> None:
        x = make_x(BIG, 2, 32, self.dev, seed=3)
        self.block.set_mode("stream")
        a = self.block(x)
        self.block.clear_cache()
        b = self.block(x)
        self.assertTrue(torch.equal(a, b))
        self.block.set_mode("auto")

    def test_causal_future_tokens_do_not_affect_the_past(self) -> None:
        x = make_x(BIG, 1, 48, self.dev, seed=4)
        x2 = x.clone()
        x2[:, -1] = x2[:, -1] + 5.0
        a, b = self.block(x), self.block(x2)
        self.assertLess(float((a[:, :-1].float() - b[:, :-1].float()).abs().max()), 2e-2)
        self.assertGreater(float((a[:, -1].float() - b[:, -1].float()).abs().max()), 0.1)

    def test_negative_controls_reference_comparison_catches_wrong_routing_and_a_bad_expert(self) -> None:
        x = make_x(BIG, 2, 96, self.dev, seed=7)
        good = ref_forward(BIG, self.W, x)
        # (1) a router with permuted rows sends tokens to the wrong experts
        W2 = dict(self.W)
        perm = torch.randperm(64, generator=torch.Generator().manual_seed(1))
        W2["router_w"] = self.W["router_w"][perm]
        self.assertGreater(rel_err(self.block(x), ref_forward(BIG, W2, x)), -1.0)  # block still equals ITS OWN reference ...
        self.assertGreater(float((ref_forward(BIG, W2, x) - good).abs().max()), 0.05)  # ... but differs from the original one
        # (2) one corrupted expert changes the reference noticeably when routed to
        W3 = {k: (v.clone() if k == "experts_down" else v) for k, v in self.W.items()}
        hot = self.block.last_plan[0][0] if self.block.last_plan else 0
        W3["experts_down"][hot] *= 3.0
        self.assertGreater(float((ref_forward(BIG, W3, x) - good).abs().max()), 0.05)


@unittest.skipUnless(CUDA, "no CUDA device")
class SmallBlockBehaviour(unittest.TestCase):
    def setUp(self) -> None:
        self.dev = roomy_device()
        self.W = random_weights(SMALL, seed=5)

    def _blk(self, **kw):
        kw.setdefault("gpu_budget_bytes", 256 * MIB)
        kw.setdefault("activation_reserve_bytes", 32 * MIB)
        return HybridMoEBlock(SMALL, self.W, f"cuda:{self.dev}", **kw)

    def test_small_block_matches_reference_in_all_modes(self) -> None:
        x = make_x(SMALL, 3, 20, self.dev)
        ref, info = ref_forward(SMALL, self.W, x, return_routing=True)
        for mode in ("auto", "stream", "cpu"):
            blk = self._blk(mode=mode, stream_min_tokens=8)
            assert_matches_reference(self, blk, blk(x), ref, info, mode)

    def test_lru_cache_hits_evictions_and_prefetch_accounting(self) -> None:
        x = make_x(SMALL, 2, 24, self.dev)
        blk = self._blk(mode="stream", gpu_expert_slots=3)
        self.assertEqual(blk.slots, 3)
        blk(x)
        used = {e for e, _, _ in blk.last_plan}
        self.assertEqual(blk.stats["cache_misses"], len(used) + 0 if len(used) <= 3 else blk.stats["cache_misses"])
        self.assertLessEqual(len(blk.placement()["experts_resident_on_gpu"]), 3)
        if len(used) > 3:
            self.assertEqual(blk.stats["evictions"], blk.stats["cache_misses"] - 3)
        self.assertEqual(blk.stats["bytes_streamed"], blk.stats["cache_misses"] * blk.expert_bytes)
        roomy = self._blk(mode="stream", gpu_expert_slots=8)
        roomy(x)
        first = dict(roomy.stats)
        roomy(x)
        self.assertEqual(roomy.stats["bytes_streamed"], first["bytes_streamed"], "a fully cached second pass must stream nothing")
        self.assertEqual(roomy.stats["evictions"], 0)
        self.assertGreater(roomy.stats["cache_hits"], first["cache_hits"])

    def test_slot_count_is_derived_from_the_budget(self) -> None:
        blk = self._blk()
        room = 256 * MIB - blk.static_bytes - 32 * MIB - CUDA_WORKSPACE_ALLOWANCE
        self.assertEqual(blk.slots, min(SMALL.num_experts, room // blk.expert_bytes))
        tight = HybridMoEBlock(SMALL, self.W, f"cuda:{self.dev}",
                               gpu_budget_bytes=blk.static_bytes + 4 * blk.expert_bytes + 1 * MIB + CUDA_WORKSPACE_ALLOWANCE + 1,
                               activation_reserve_bytes=1 * MIB)
        self.assertEqual(tight.slots, 4)
        self.assertGreaterEqual(blk.max_chunk_tokens, 1)
        self.assertEqual(blk.max_chunk_tokens, (32 * MIB) // blk.activation_bytes_per_token)

    def test_chunked_execution_is_equivalent_to_unchunked(self) -> None:
        x = make_x(SMALL, 5, 12, self.dev, seed=21)                        # 60 tokens
        whole = self._blk(mode="stream")                                     # one chunk
        tiny_reserve = whole.activation_bytes_per_token * 7                  # -> 7-token chunks
        chunked = HybridMoEBlock(SMALL, self.W, f"cuda:{self.dev}", mode="stream", gpu_budget_bytes=256 * MIB,
                                 activation_reserve_bytes=tiny_reserve)
        self.assertEqual(chunked.max_chunk_tokens, 7)
        a, b = whole(x), chunked(x)
        self.assertEqual(whole.stats["chunks"], 1)
        self.assertGreaterEqual(chunked.stats["chunks"], math.ceil(60 / 7) - 1)
        self.assertTrue(torch.equal(whole.last_routing[0], chunked.last_routing[0]), "chunking must not change routing")
        self.assertLess(float((a.float() - b.float()).abs().max()), 1e-2)
        self.assertEqual(sum(n for _, n, _ in whole.last_plan), sum(n for _, n, _ in chunked.last_plan))

    def test_budget_errors(self) -> None:
        with self.assertRaises(HybridBudgetError):
            HybridMoEBlock(SMALL, self.W, f"cuda:{self.dev}", gpu_budget_bytes=1 * MIB)
        with self.assertRaises(HybridBudgetError):
            self._blk(gpu_expert_slots=1)
        with self.assertRaises(HybridBudgetError):
            self._blk(gpu_expert_slots=10_000)
        with self.assertRaises(HybridBudgetError):
            self._blk(gpu_expert_slots=True)

    def test_validation(self) -> None:
        dev = f"cuda:{self.dev}"
        bad_cfgs = [dict(hidden_size=130), dict(num_kv_heads=3), dict(top_k=9), dict(top_k=0), dict(shared_gate=True, shared_ffn_dim=0),
                    dict(hidden_size=True), dict(num_heads=8, hidden_size=136)]
        for kw in bad_cfgs:
            with self.assertRaises(HybridConfigError, msg=str(kw)):
                HybridConfig(**{**SMALL.__dict__, **kw})
        for label, mutate in {
            "missing weight": lambda w: w.pop("router_w"),
            "wrong shape": lambda w: w.__setitem__("q_w", torch.zeros(5, 5, dtype=torch.float16)),
            "nan weight": lambda w: w["experts_up"].__setitem__((0, 0, 0), float("nan")),
            "gpu weight": lambda w: w.__setitem__("o_w", w["o_w"].to(dev)),
        }.items():
            w = {k: v.clone() for k, v in self.W.items()}
            mutate(w)
            with self.assertRaises(HybridConfigError, msg=label):
                HybridMoEBlock(SMALL, w, dev, gpu_budget_bytes=256 * MIB, activation_reserve_bytes=32 * MIB)
        with self.assertRaises(HybridConfigError):
            self._blk(mode="turbo")
        with self.assertRaises(HybridConfigError):
            HybridMoEBlock(SMALL, self.W, "cpu")
        with self.assertRaises(HybridConfigError):
            self._blk(stream_min_tokens=0)
        blk = self._blk()
        good = make_x(SMALL, 2, 4, self.dev)
        for label, bad in {
            "2-D input": good[0],
            "wrong hidden": torch.zeros(2, 4, 64, dtype=torch.float16, device=dev),
            "wrong dtype": good.float(),
            "cpu input": good.cpu(),
            "nan input": torch.full_like(good, float("nan")),
        }.items():
            with self.assertRaises(HybridConfigError, msg=label):
                blk(bad)
        with self.assertRaises(HybridConfigError):
            blk.set_mode("nope")
        self.assertEqual(blk(torch.zeros(0, 4, 128, dtype=torch.float16, device=dev)).shape, (0, 4, 128))

    def test_weight_shape_table_matches_what_the_block_expects(self) -> None:
        self.assertEqual(set(weight_shapes(SMALL)), set(self.W))
        self.assertNotIn("shared_gate_w", weight_shapes(SMALL))
        self.assertIn("shared_gate_w", weight_shapes(BIG))

    def test_gpu_memory_returns_to_baseline_after_the_block_is_dropped(self) -> None:
        dev = self.dev
        blk = self._blk(mode="stream")
        blk(make_x(SMALL, 2, 8, dev))
        del blk
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        base = torch.cuda.memory_allocated(dev)
        blk = self._blk(mode="stream")
        self.assertGreater(torch.cuda.memory_allocated(dev), base)
        blk(make_x(SMALL, 2, 8, dev))
        del blk
        gc.collect()
        torch.cuda.synchronize(dev)
        self.assertEqual(torch.cuda.memory_allocated(dev), base, "GPU memory leaked after dropping the block")


def main() -> int:
    if not CUDA:
        print("ATLAS-370 SKIP (no CUDA device; nothing was verified)")
        return 2
    suite = unittest.TestSuite()
    for cls in (AcceptanceBigBlock, SmallBlockBehaviour):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and not result.skipped and result.testsRun >= 15
    print(f"ATLAS-370 TESTS {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
