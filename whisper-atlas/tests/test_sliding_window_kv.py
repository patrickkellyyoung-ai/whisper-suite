"""Masked full-attention and fixed-storage checks for ATLAS-410."""
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.kv.sliding_window_kv import SlidingWindowKV


@pytest.mark.parametrize("window,batch,kv_heads,q_heads", [
    (1, 1, 1, 1), (4, 2, 2, 4), (8, 1, 1, 4),
])
def test_matches_masked_full_attention_over_twice_the_window(window, batch, kv_heads, q_heads):
    generator = torch.Generator().manual_seed(410)
    tokens, dim = 2 * window, 8
    q = torch.randn(batch, q_heads, tokens, dim, generator=generator)
    k = torch.randn(batch, kv_heads, tokens, dim, generator=generator)
    v = torch.randn(batch, kv_heads, tokens, dim, generator=generator)
    positions = torch.arange(tokens)
    mask = ((positions[None, :] <= positions[:, None]) &
            (positions[None, :] > positions[:, None] - window))
    expected = F.scaled_dot_product_attention(
        q, k.repeat_interleave(q_heads // kv_heads, 1),
        v.repeat_interleave(q_heads // kv_heads, 1),
        attn_mask=mask, dropout_p=0,
    )
    cache = SlidingWindowKV(window, batch_size=batch, num_kv_heads=kv_heads, head_dim=dim)
    pointers = (cache._keys.data_ptr(), cache._values.data_ptr())
    outputs = []
    for position in range(tokens):
        cache.append(k[:, :, position:position + 1], v[:, :, position:position + 1],
                     start_position=position)
        outputs.append(cache.attend(q[:, :, position:position + 1]))
        assert cache.length <= window
        assert cache.nbytes == 2 * batch * kv_heads * window * dim * k.element_size()
        assert pointers == (cache._keys.data_ptr(), cache._values.data_ptr())
    torch.testing.assert_close(torch.cat(outputs, 2), expected, atol=1e-6, rtol=1e-6)
    keys, values, stored_positions = cache.get()
    torch.testing.assert_close(keys, k[:, :, -window:])
    torch.testing.assert_close(values, v[:, :, -window:])
    assert stored_positions.tolist() == list(range(tokens - window, tokens))


@pytest.mark.parametrize("chunks", [[2, 3, 1, 4], [10], [1] * 10])
def test_large_prefill_chunks_and_wrap_keep_exact_latest_tokens(chunks):
    cache = SlidingWindowKV(4, head_dim=2)
    keys = torch.arange(20, dtype=torch.float32).reshape(1, 1, 10, 2)
    values = -keys
    position = 0
    for count in chunks:
        cache.append(keys[:, :, position:position + count],
                     values[:, :, position:position + count])
        position += count
        k, v, positions = cache.get()
        start = max(0, position - 4)
        torch.testing.assert_close(k, keys[:, :, start:position])
        torch.testing.assert_close(v, values[:, :, start:position])
        assert positions.tolist() == list(range(start, position))


def test_reset_reuses_storage_and_absolute_position():
    cache = SlidingWindowKV(3, head_dim=2)
    input = torch.ones(1, 1, 2, 2)
    cache.append(input, input)
    pointer = cache._keys.data_ptr()
    cache.reset(100)
    assert cache.length == 0 and cache.get()[2].numel() == 0
    with pytest.raises(RuntimeError, match="empty"):
        cache.attend(input[:, :, :1])
    cache.append(input, input, start_position=100)
    assert cache.get()[2].tolist() == [100, 101]
    assert cache._keys.data_ptr() == pointer


def test_invalid_append_does_not_mutate_ring():
    cache = SlidingWindowKV(4, head_dim=2)
    keys = torch.ones(1, 1, 1, 2)
    cache.append(keys, -keys)
    for bad in (torch.ones(1, 2, 1, 2), keys.double(), keys[:, :, :0],
                torch.ones(1, 1, 2, 2)):
        with pytest.raises(ValueError):
            cache.append(keys, bad)
        assert cache.next_position == 1
        torch.testing.assert_close(cache.get()[0], keys)
    with pytest.raises(ValueError, match="start_position"):
        cache.append(keys, keys, start_position=0)
    for query in (torch.ones(1, 1, 2, 2), torch.ones(2, 1, 1, 2), keys.double()):
        with pytest.raises(ValueError):
            cache.attend(query)
    with pytest.raises(ValueError, match="scale"):
        cache.attend(keys, scale=float("nan"))


def test_append_does_not_retain_autograd_graph():
    cache = SlidingWindowKV(2, head_dim=2)
    keys = torch.ones(1, 1, 1, 2, requires_grad=True)
    cache.append(keys, keys)
    assert not cache._keys.requires_grad and cache._keys.grad_fn is None
    assert not cache._values.requires_grad and cache._values.grad_fn is None


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_410_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
