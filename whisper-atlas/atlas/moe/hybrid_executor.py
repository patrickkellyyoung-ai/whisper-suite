"""Hybrid GPU-attention + CPU-expert execution of a sparse MoE transformer block (ATLAS-370).

One pre-norm transformer block::

    h = x + Attention(RMSNorm(x))                       -> GPU (RTX 3050)
    y = h + sum_k w_k * Expert_k(RMSNorm(h)) + Shared   -> router/norm/shared on GPU, routed experts HOST-RESIDENT

Placement
  * GPU, always resident: attention q/k/v/o, both RMSNorms, the router gate, the shared expert (+ its gate).
  * CPU (pinned RAM): every routed expert's SwiGLU weights. A 64-expert block is far larger than a small
    GPU budget, so experts are never all resident.
Per-expert execution policy (``mode``)
  * ``"stream"``: copy the expert's weights to a small LRU slot cache in VRAM (next expert prefetched on a copy
                  stream while the current one computes) and run it on the GPU.
  * ``"cpu"``   : move only the (tiny) activations to the host, run the expert there, move the result back.
  * ``"auto"``  : experts already cached run on the GPU; otherwise experts that received >= ``stream_min_tokens``
                  tokens amortize a weight transfer and are streamed, the rest run on the CPU.
The GPU budget is enforced up front: static weights + at least two expert slots + an activation reserve must fit
or construction raises ``HybridBudgetError``; the slot count is derived from what is left.

Routing reuses ``atlas.moe.router.route_experts`` and the stable expert-major dispatch in ``atlas.moe.dispatch``.

Pass token on self-test: ATLAS-370 PASS
"""
from __future__ import annotations

import math
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.moe.config import MoEConfig  # noqa: E402
from atlas.moe.dispatch import group_tokens, scatter_outputs  # noqa: E402
from atlas.moe.router import route_experts  # noqa: E402

MIB = 2**20
CUDA_WORKSPACE_ALLOWANCE = 32 * MIB   # cuBLAS workspace (~8 MiB on Ampere), SDPA scratch and allocator rounding
MODES = ("auto", "stream", "cpu")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class HybridConfigError(ValueError):
    """Invalid block geometry, weights, device or mode."""


class HybridBudgetError(HybridConfigError):
    """The GPU budget cannot hold the static weights plus the minimum expert working set."""


@dataclass(frozen=True)
class HybridConfig:
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    num_experts: int
    top_k: int
    expert_ffn_dim: int
    shared_ffn_dim: int = 0          # 0 = no shared expert
    shared_gate: bool = False        # Qwen2-MoE style sigmoid gate on the shared expert
    norm_topk_prob: bool = True
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        for name in ("hidden_size", "num_heads", "num_kv_heads", "num_experts", "top_k", "expert_ffn_dim"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise HybridConfigError(f"{name} must be a positive integer, got {v!r}")
        if isinstance(self.shared_ffn_dim, bool) or not isinstance(self.shared_ffn_dim, int) or self.shared_ffn_dim < 0:
            raise HybridConfigError(f"shared_ffn_dim must be >= 0, got {self.shared_ffn_dim!r}")
        if self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
            raise HybridConfigError("hidden_size must divide into num_heads with an even head_dim (RoPE)")
        if self.num_heads % self.num_kv_heads:
            raise HybridConfigError("num_heads must be a multiple of num_kv_heads (GQA)")
        if self.top_k > self.num_experts:
            raise HybridConfigError("top_k cannot exceed num_experts")
        if self.shared_gate and not self.shared_ffn_dim:
            raise HybridConfigError("shared_gate requires a shared expert")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    def moe_config(self) -> MoEConfig:
        return MoEConfig(num_experts=self.num_experts, top_k=self.top_k, norm_topk_prob=self.norm_topk_prob,
                         shared_experts=1 if self.shared_ffn_dim else 0, expert_ffn_dim=self.expert_ffn_dim,
                         shared_ffn_dim=self.shared_ffn_dim or None)

    def expert_params(self) -> int:
        return 3 * self.hidden_size * self.expert_ffn_dim


def weight_shapes(cfg: HybridConfig) -> dict[str, tuple[int, ...]]:
    h, kv, f, e = cfg.hidden_size, cfg.kv_dim, cfg.expert_ffn_dim, cfg.num_experts
    shapes = {"attn_norm": (h,), "q_w": (h, h), "k_w": (kv, h), "v_w": (kv, h), "o_w": (h, h), "ffn_norm": (h,),
              "router_w": (e, h), "experts_gate": (e, f, h), "experts_up": (e, f, h), "experts_down": (e, h, f)}
    if cfg.shared_ffn_dim:
        s = cfg.shared_ffn_dim
        shapes.update({"shared_gate_proj": (s, h), "shared_up": (s, h), "shared_down": (h, s)})
        if cfg.shared_gate:
            shapes["shared_gate_w"] = (1, h)
    return shapes


def random_weights(cfg: HybridConfig, seed: int, dtype: torch.dtype = torch.float16) -> dict[str, torch.Tensor]:
    """Deterministic CPU weights scaled so activations stay O(1)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for name, shape in weight_shapes(cfg).items():
        if name.endswith("norm"):
            t = 1.0 + 0.1 * torch.randn(shape, generator=g)
        else:
            t = torch.randn(shape, generator=g) / math.sqrt(shape[-1])
        out[name] = t.to(dtype)
    return out


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def _rope(x: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate-half RoPE on [B, heads, S, D]."""
    d = x.shape[-1]
    pos = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos[:, None] * inv[None, :]
    cos, sin = torch.cat([ang.cos()] * 2, dim=-1), torch.cat([ang.sin()] * 2, dim=-1)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class HybridMoEBlock:
    def __init__(self, cfg: HybridConfig, weights: Mapping[str, torch.Tensor], device: str | torch.device = "cuda:0",
                 mode: str = "auto", gpu_budget_bytes: int = 512 * MIB, gpu_expert_slots: Optional[int] = None,
                 stream_min_tokens: int = 32, activation_reserve_bytes: int = 128 * MIB, dtype: torch.dtype = torch.float16) -> None:
        if mode not in MODES:
            raise HybridConfigError(f"mode must be one of {MODES}, got {mode!r}")
        if dtype not in DTYPES:
            raise HybridConfigError(f"dtype must be one of {DTYPES}")
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise HybridConfigError("hybrid execution needs a CUDA device")
        for name, v in (("gpu_budget_bytes", gpu_budget_bytes), ("stream_min_tokens", stream_min_tokens), ("activation_reserve_bytes", activation_reserve_bytes)):
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise HybridConfigError(f"{name} must be a positive integer, got {v!r}")
        shapes = weight_shapes(cfg)
        missing = sorted(set(shapes) - set(weights))
        if missing:
            raise HybridConfigError(f"missing weights: {missing}")
        for name, shape in shapes.items():
            t = weights[name]
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape:
                raise HybridConfigError(f"weight {name!r}: expected shape {shape}, got {getattr(t, 'shape', type(t).__name__)}")
            if t.device.type != "cpu":
                raise HybridConfigError(f"weight {name!r} must be provided on the CPU (the block places it)")
            if not torch.isfinite(t).all():
                raise HybridConfigError(f"weight {name!r} contains non-finite values")

        self.cfg, self.mode, self.dtype = cfg, mode, dtype
        self.device = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
        self.stream_min_tokens = stream_min_tokens
        self.gpu_budget_bytes = gpu_budget_bytes
        self._moe_cfg = cfg.moe_config()

        # ---- GPU-resident weights -------------------------------------------------------------------------------
        gpu_names = [n for n in shapes if not n.startswith("experts_")]
        self.gpu: dict[str, torch.Tensor] = {n: weights[n].to(dtype).to(self.device) for n in gpu_names}
        self.static_bytes = sum(t.numel() * t.element_size() for t in self.gpu.values())

        # ---- host-resident experts (pinned when possible) ----------------------------------------------------------
        self.host: dict[str, torch.Tensor] = {}
        self.pinned = True
        for n in ("experts_gate", "experts_up", "experts_down"):
            t = weights[n].to(dtype).contiguous().clone()
            try:
                t = t.pin_memory()
            except RuntimeError:
                self.pinned = False
            self.host[n] = t
        self.expert_bytes = cfg.expert_params() * torch.empty((), dtype=dtype).element_size()

        # ---- budget -> slot count ------------------------------------------------------------------------------------
        elem = torch.empty((), dtype=dtype).element_size()
        # Upper bound of activation temporaries per token: routed copies (k per token: gathered tokens, expert outputs, their
        # concatenation in `dtype`, plus fp32 casts/weighted terms and finite-check masks), fp32 residual/accumulators, attention.
        self.activation_bytes_per_token = cfg.hidden_size * (cfg.top_k * (3 * elem + 9) + 12 + 10 * elem)
        self.max_chunk_tokens = max(1, activation_reserve_bytes // self.activation_bytes_per_token)
        self.overhead_bytes = CUDA_WORKSPACE_ALLOWANCE
        room = gpu_budget_bytes - self.static_bytes - activation_reserve_bytes - self.overhead_bytes
        derived = room // self.expert_bytes if room > 0 else 0
        if derived < 2:
            raise HybridBudgetError(
                f"GPU budget {gpu_budget_bytes / MIB:.0f} MiB cannot hold static weights {self.static_bytes / MIB:.1f} MiB + "
                f"activation reserve {activation_reserve_bytes / MIB:.0f} MiB + CUDA workspace allowance {self.overhead_bytes / MIB:.0f} MiB "
                f"+ 2 expert slots of {self.expert_bytes / MIB:.1f} MiB")
        slots = derived if gpu_expert_slots is None else gpu_expert_slots
        if isinstance(slots, bool) or not isinstance(slots, int) or not 2 <= slots <= derived:
            raise HybridBudgetError(f"gpu_expert_slots must be an integer in [2, {derived}] for this budget, got {gpu_expert_slots!r}")
        self.slots = min(slots, cfg.num_experts)

        self._cache: OrderedDict[int, tuple[dict[str, torch.Tensor], torch.cuda.Event]] = OrderedDict()
        self._prefetched: set[int] = set()
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self.stats = self._fresh_stats()
        self.last_plan: list[tuple[int, int, str]] = []
        self.last_routing: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    # ------------------------------------------------------------------ introspection
    @staticmethod
    def _fresh_stats() -> dict[str, int]:
        return {"experts_run_gpu": 0, "experts_run_cpu": 0, "cache_hits": 0, "cache_misses": 0, "bytes_streamed": 0,
                "evictions": 0, "forwards": 0, "chunks": 0}

    def reset_stats(self) -> None:
        self.stats = self._fresh_stats()

    def placement(self) -> dict[str, Any]:
        return {
            "gpu": {n: str(t.device) for n, t in self.gpu.items()},
            "host": {n: str(t.device) + (" (pinned)" if t.is_pinned() else "") for n, t in self.host.items()},
            "experts_resident_on_gpu": sorted(self._cache),
            "slots": self.slots,
        }

    def gpu_resident_bytes(self) -> int:
        cached = sum(t.numel() * t.element_size() for tensors, _ in self._cache.values() for t in tensors.values())
        return self.static_bytes + cached

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise HybridConfigError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode

    def clear_cache(self) -> None:
        torch.cuda.synchronize(self.device)
        self._cache.clear()

    # ------------------------------------------------------------------ GPU pieces
    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        c, g = self.cfg, self.gpu
        b, s, h = x.shape
        n = _rms_norm(x, g["attn_norm"], c.rms_eps)
        q = (n @ g["q_w"].t()).view(b, s, c.num_heads, c.head_dim).transpose(1, 2)
        k = (n @ g["k_w"].t()).view(b, s, c.num_kv_heads, c.head_dim).transpose(1, 2)
        v = (n @ g["v_w"].t()).view(b, s, c.num_kv_heads, c.head_dim).transpose(1, 2)
        q, k = _rope(q, c.rope_theta), _rope(k, c.rope_theta)
        rep = c.num_heads // c.num_kv_heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return o.transpose(1, 2).reshape(b, s, h) @ g["o_w"].t()

    def _shared(self, n: torch.Tensor) -> Optional[torch.Tensor]:
        g = self.gpu
        if not self.cfg.shared_ffn_dim:
            return None
        out = (F.silu(n @ g["shared_gate_proj"].t()) * (n @ g["shared_up"].t())) @ g["shared_down"].t()
        if self.cfg.shared_gate:
            out = (out.float() * torch.sigmoid((n @ g["shared_gate_w"].t()).float())).to(n.dtype)
        return out

    # ------------------------------------------------------------------ expert placement
    def _fetch(self, e: int, count_hit: bool = True) -> tuple[dict[str, torch.Tensor], torch.cuda.Event]:
        """Ensure expert ``e`` is (being) copied into the VRAM slot cache; LRU-evict if full."""
        if e in self._cache:
            self._cache.move_to_end(e)
            if count_hit:
                self.stats["cache_hits"] += 1
            return self._cache[e]
        self.stats["cache_misses"] += 1
        while len(self._cache) >= self.slots:
            self._cache.popitem(last=False)
            self.stats["evictions"] += 1
        with torch.cuda.stream(self._copy_stream):
            tensors = {n.replace("experts_", ""): self.host[n][e].to(self.device, non_blocking=True) for n in self.host}
            event = torch.cuda.Event()
            event.record(self._copy_stream)
        self.stats["bytes_streamed"] += self.expert_bytes
        self._cache[e] = (tensors, event)
        return self._cache[e]

    def _run_gpu(self, e: int, tokens: torch.Tensor, next_expert: Optional[int] = None) -> torch.Tensor:
        prefetched = e in self._prefetched          # its miss was already counted when the prefetch was issued
        self._prefetched.discard(e)
        tensors, event = self._fetch(e, count_hit=not prefetched)   # 1) make the running expert resident
        if next_expert is not None and next_expert not in self._cache:
            self._fetch_protecting(next_expert, keep=e)             # 2) overlap the NEXT expert's copy with this compute
            self._prefetched.add(next_expert)
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(event)
        for t in tensors.values():
            t.record_stream(cur)
        out = (F.silu(tokens @ tensors["gate"].t()) * (tokens @ tensors["up"].t())) @ tensors["down"].t()
        self.stats["experts_run_gpu"] += 1
        return out

    def _run_cpu(self, e: int, tokens: torch.Tensor) -> torch.Tensor:
        x = tokens.float().cpu()
        gate, up, down = (self.host[n][e].float() for n in ("experts_gate", "experts_up", "experts_down"))
        y = (F.silu(x @ gate.t()) * (x @ up.t())) @ down.t()
        self.stats["experts_run_cpu"] += 1
        return y.to(self.device, dtype=tokens.dtype)

    def _choose(self, e: int, n_tokens: int) -> str:
        if self.mode == "stream":
            return "gpu"
        if self.mode == "cpu":
            return "cpu"
        if e in self._cache or n_tokens >= self.stream_min_tokens:
            return "gpu"
        return "cpu"

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        if not isinstance(x, torch.Tensor) or x.dim() != 3 or x.shape[-1] != c.hidden_size:
            raise HybridConfigError(f"x must be [batch, seq, {c.hidden_size}], got {tuple(getattr(x, 'shape', ()))}")
        if x.device != self.device or x.dtype != self.dtype:
            raise HybridConfigError(f"x must be {self.dtype} on {self.device}, got {x.dtype} on {x.device}")
        if x.shape[0] == 0 or x.shape[1] == 0:
            return x.clone()
        if not torch.isfinite(x).all():
            raise HybridConfigError("x contains non-finite values")

        # Large batches run in chunks so activation temporaries stay inside the reserve (routing and experts are
        # per-token, so chunking is mathematically equivalent). Attention chunks by whole batch rows.
        rows = max(1, self.max_chunk_tokens // x.shape[1])
        outs: list[torch.Tensor] = []
        plans: list[tuple[int, int, str]] = []
        routings: list[tuple[torch.Tensor, torch.Tensor]] = []
        for r0 in range(0, x.shape[0], rows):
            xr = x[r0:r0 + rows]
            h = xr + self._attention(xr)
            n = _rms_norm(h, self.gpu["ffn_norm"], c.rms_eps)
            flat = n.reshape(-1, c.hidden_size)
            parts = [self._moe_tokens(flat[t0:t0 + self.max_chunk_tokens], plans, routings)
                     for t0 in range(0, flat.shape[0], self.max_chunk_tokens)]
            routed = (torch.cat(parts) if len(parts) > 1 else parts[0]).reshape(h.shape)
            shared = self._shared(n)
            y = h.float() + routed.float() + (shared.float() if shared is not None else 0.0)
            outs.append(y.to(self.dtype))
            self.stats["chunks"] += len(parts)
        self.last_plan = plans
        self.last_routing = (torch.cat([r[0] for r in routings]), torch.cat([r[1] for r in routings]))
        self.stats["forwards"] += 1
        return torch.cat(outs) if len(outs) > 1 else outs[0]

    def _moe_tokens(self, flat: torch.Tensor, plans: list, routings: list) -> torch.Tensor:
        """Route one token chunk [t, H], run its experts under the placement policy, return the routed sum [t, H]."""
        c = self.cfg
        logits = flat @ self.gpu["router_w"].t()
        idx, w = route_experts(logits.float(), self._moe_cfg)
        routings.append((idx, w))
        packed = group_tokens(flat, idx, w, c.num_experts)
        bounds = packed.offsets.tolist()
        decisions = [(e, bounds[e + 1] - bounds[e], None) for e in range(c.num_experts) if bounds[e + 1] > bounds[e]]
        decisions = [(e, cnt, self._choose(e, cnt)) for e, cnt, _ in decisions]
        plans.extend(decisions)
        self._prefetched.clear()
        gpu_order = [e for e, _, where in decisions if where == "gpu"]
        pieces: list[torch.Tensor] = []
        for e, cnt, where in decisions:
            if where == "gpu":
                pos = gpu_order.index(e)
                nxt = gpu_order[pos + 1] if pos + 1 < len(gpu_order) and self.slots >= 2 else None
                pieces.append(self._run_gpu(e, packed.tokens[bounds[e]:bounds[e + 1]], nxt))
            else:
                pieces.append(self._run_cpu(e, packed.tokens[bounds[e]:bounds[e + 1]]))
        return scatter_outputs(torch.cat(pieces, dim=0), packed)

    def _fetch_protecting(self, e: int, keep: int) -> None:
        """Prefetch ``e`` without evicting ``keep`` (the expert about to run)."""
        if keep in self._cache:
            self._cache.move_to_end(keep)
        self._fetch(e)
        if keep in self._cache:
            self._cache.move_to_end(keep)
        else:  # pragma: no cover - slots>=2 guarantees keep survives one insertion
            raise HybridConfigError("internal: prefetch evicted the running expert")

    __call__ = forward


# ----------------------------------------------------------------------------- self-test


def main() -> int:
    """Quick end-to-end check, then the full pytest-style suite; token only if everything passes."""
    if not torch.cuda.is_available():
        print("ATLAS-370 SKIP (no CUDA device; nothing was verified)")
        return 2
    import importlib.util

    cfg = HybridConfig(hidden_size=128, num_heads=4, num_kv_heads=2, num_experts=16, top_k=2, expert_ffn_dim=256, shared_ffn_dim=256)
    w = random_weights(cfg, seed=370)
    dev = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
    blk = HybridMoEBlock(cfg, w, f"cuda:{dev}", mode="auto", gpu_budget_bytes=256 * MIB, activation_reserve_bytes=32 * MIB, stream_min_tokens=8)
    y = blk(torch.randn(2, 16, 128, device=f"cuda:{dev}", dtype=torch.float16))
    ok = bool(torch.isfinite(y).all()) and y.shape == (2, 16, 128)
    print(f"  [{'ok' if ok else 'FAIL'}] quick check: 16-expert block ran on cuda:{dev}, plan={[(e, n, w_) for e, n, w_ in blk.last_plan][:4]}...")
    if not ok:
        print("ATLAS-370 FAIL")
        return 1
    del blk
    tests = _ROOT / "tests" / "test_moe_hybrid_executor.py"
    if not tests.is_file():
        print("ATLAS-370 FAIL (tests/test_moe_hybrid_executor.py is missing)")
        return 1
    spec = importlib.util.spec_from_file_location("_atlas370_tests", tests)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.main() != 0:
        print("ATLAS-370 FAIL")
        return 1
    print("ATLAS-370 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
