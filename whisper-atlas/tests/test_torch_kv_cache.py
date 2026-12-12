import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

import torch.nn.functional as F  # noqa: E402
from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.backends.torch_kv_cache import GpuKVCacheManager, SessionKVCache  # noqa: E402
from atlas.qa.numerical import compare_logits  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402


def _rope_at(x, pos, theta):
    """RoPE for a single position (chunk shape (1, heads, 1, dim))."""
    d = x.shape[-1]
    half = d // 2
    freqs = torch.exp(-math.log(theta)
                      * torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
    ang = float(pos) * freqs
    cos = torch.cos(ang).view(1, 1, 1, half)
    sin = torch.sin(ang).view(1, 1, 1, half)
    return torch.cat([x[..., :half] * cos - x[..., half:] * sin,
                      x[..., :half] * sin + x[..., half:] * cos], dim=-1)


@torch.no_grad()
def _cached_logits(model, cache: SessionKVCache, token_id: int) -> torch.Tensor:
    """Exact cached decode step: per layer project -> append K/V -> attend over cache."""
    m = model.module
    pos = cache.length
    idx = torch.tensor([[token_id]], dtype=torch.long, device=m.embed_tokens.weight.device)
    x = m.embed_tokens(idx)
    n_rep = m.n_heads // m.n_kv_heads
    for li, lyr in enumerate(m.layers):
        h = m._rms(x, lyr["input_layernorm"][0])
        q = _rope_at(lyr["q_proj"](h).view(1, 1, m.n_heads, m.head_dim).transpose(1, 2), pos, m.rope_theta)
        k = _rope_at(lyr["k_proj"](h).view(1, 1, m.n_kv_heads, m.head_dim).transpose(1, 2), pos, m.rope_theta)
        v = lyr["v_proj"](h).view(1, 1, m.n_kv_heads, m.head_dim).transpose(1, 2)
        cache._k[li][:, :, pos:pos + 1, :] = k
        cache._v[li][:, :, pos:pos + 1, :] = v
        cur_len = pos + 1
        K = cache._k[li][:, :, :cur_len, :]
        V = cache._v[li][:, :, :cur_len, :]
        if n_rep > 1:
            K = K.repeat_interleave(n_rep, dim=1)
            V = V.repeat_interleave(n_rep, dim=1)
        attn = F.scaled_dot_product_attention(q, K, V, is_causal=False)
        x = x + lyr["o_proj"](attn.transpose(1, 2).contiguous().view(1, 1, m.d_model))
        h2 = m._rms(x, lyr["post_attention_layernorm"][0])
        x = x + lyr["down_proj"](F.silu(lyr["gate_proj"](h2)) * lyr["up_proj"](h2))
    cache.length = pos + 1
    return m.lm_head(m._rms(x, m.norm))[0, -1]


def test_cached_decode_matches_uncached_prefill_within_1e4():
    ref = load_reference()
    source = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    model = TorchCudaModel.from_source(source, device="cuda:0")
    m = model.module
    cache = SessionKVCache(n_layers=m.cfg["num_hidden_layers"],
                           n_kv_heads=m.n_kv_heads, max_seq_len=64,
                           head_dim=m.head_dim, device="cuda:0")
    ids = list(ref["prompt_ids"])
    max_diff = 0.0
    try:
        # Prefill token-by-token through the cache; every step's logits must
        # match the uncached full-forward logits at that position.
        last_cached = None
        for pos, tok in enumerate(ids):
            last_cached = _cached_logits(model, cache, tok)
            full = model.forward(ids[:pos + 1])[-1]
            cmp = compare_logits([last_cached.cpu().tolist()], [full.cpu().tolist()],
                                 atol=1e-4, rtol=1e-4)
            max_diff = max(max_diff, cmp.max_abs)
            assert cmp.passed, (pos, cmp.reasons, cmp.max_abs)
        # Greedy decode: feed each generated token back through the cache and
        # compare against the uncached forward over the extended sequence.
        generated = [int(torch.argmax(last_cached).item())]
        seq = ids + generated
        for _ in range(7):
            cached = _cached_logits(model, cache, seq[-1])
            full = model.forward(seq)[-1]
            cmp = compare_logits([cached.cpu().tolist()], [full.cpu().tolist()],
                                 atol=1e-4, rtol=1e-4)
            max_diff = max(max_diff, cmp.max_abs)
            assert cmp.passed, cmp.reasons
            nxt = int(torch.argmax(full).item())
            generated.append(nxt)
            seq.append(nxt)
        print(f"cached-vs-uncached max_abs over prefill+decode: {max_diff:.3e}")
        assert generated == ref["expected_greedy_next_8"]
    finally:
        cache.free()


def test_byte_accounting_exact_and_free_releases():
    mgr = GpuKVCacheManager(n_layers=2, n_kv_heads=2, max_seq_len=128, head_dim=16,
                            device="cuda:0", dtype=torch.float32)
    mgr.create_session("a")
    mgr.create_session("b")
    per_session = 2 * 2 * 2 * 128 * 16 * 4  # layers*2(K+V)*kv_heads*seq*head_dim*4B
    assert mgr.session_bytes("a") == per_session
    assert mgr.total_bytes() == 2 * per_session
    tiny = SessionKVCache(n_layers=1, n_kv_heads=1, max_seq_len=2, head_dim=4, device="cuda:0")
    k = torch.zeros(1, 1, 1, 4, device="cuda:0")
    with pytest.raises(ValueError) as exc:
        tiny.append_all([torch.zeros(1, 1, 2, 4, device="cuda:0")], [k])
    assert isinstance(exc.value, ValueError)
    tiny.append_all([k], [k])
    tiny.append_all([k], [k])
    with pytest.raises(OverflowError) as exc:
        tiny.append_all([k], [k])
    assert isinstance(exc.value, OverflowError)
    tiny.free()
    assert tiny.nbytes == 0
    tiny.free()  # idempotent
    with pytest.raises(RuntimeError) as exc:
        tiny.append_all([k], [k])
    assert isinstance(exc.value, RuntimeError)
    mgr.free_session("a")
    assert mgr.session_bytes("a") == 0 and mgr.total_bytes() == per_session
    mgr.free_all()
    assert mgr.total_bytes() == 0 and mgr.sessions() == []


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("PASS: cached decode matches uncached prefill within 1e-4; byte accounting exact, free() releases")
        print("ATLAS-131 PASS: GPU KV cache with per-session VRAM accounting")
    raise SystemExit(rc)
