import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.silicon.gqa_attn import gqa_decode


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("dtype,heads,kv_heads,width,context,window", [
    (torch.float32, 8, 2, 65, 19, None),
    (torch.float16, 8, 1, 33, 17, 7),
    (torch.bfloat16, 4, 4, 129, 9, 1),
    (torch.float32, 8, 2, 1, 1, None),
    (torch.float32, 2, 1, 1024, 2, None),
])
def test_strided_gqa_mqa_matches_independent_double_attention(
        device, dtype, heads, kv_heads, width, context, window):
    assert torch.cuda.device_count() >= 2, "requires both live CUDA devices"
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(430)
    options = {"device": f"cuda:{device}", "dtype": dtype, "generator": generator}
    q = torch.randn(2, width + 3, heads, **options).permute(0, 2, 1)[..., 1:1 + width]
    k = torch.randn(2, 2 * context + 3, kv_heads, width, **options).permute(0, 2, 1, 3)
    k = k[:, :, 1:1 + 2 * context:2, :]
    v = torch.randn(width + 2, 2, kv_heads, 2 * context + 1, **options).permute(1, 2, 3, 0)
    v = v[:, :, 1:1 + 2 * context:2, 1:1 + width]
    q_before, k_before, v_before = (tensor.cpu().clone() for tensor in (q, k, v))
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream(device))
        actual = gqa_decode(q, k, v, sliding_window=window)
    stream.synchronize()
    repetitions = heads // kv_heads
    kk = k_before.double().repeat_interleave(repetitions, dim=1)
    vv = v_before.double().repeat_interleave(repetitions, dim=1)
    if window is not None:
        kk, vv = kk[:, :, -window:, :], vv[:, :, -window:, :]
    scores = torch.matmul(q_before.double().unsqueeze(2), kk.transpose(-1, -2)) / width ** 0.5
    expected = torch.matmul(scores.softmax(-1), vv).squeeze(2).to(dtype)
    tolerance = {torch.float32: 2e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(actual.cpu(), expected, rtol=tolerance, atol=tolerance)
    for original, before in zip((q, k, v), (q_before, k_before, v_before)):
        torch.testing.assert_close(original.cpu(), before, rtol=0, atol=0)


def test_stable_large_logits_and_uniform_scale():
    q = torch.tensor([[[1000., 0.], [1000., 0.]]], device="cuda")
    k = torch.tensor([[[[1000., 1.], [-1000., 2.], [0., 3.]]]], device="cuda")
    v = torch.tensor([[[[3., -2.], [5., 4.], [-1., 6.]]]], device="cuda")
    torch.testing.assert_close(gqa_decode(q, k, v).cpu(), torch.tensor([[[3., -2.], [3., -2.]]]))
    expected = v.mean(dim=2).repeat_interleave(2, dim=1)
    torch.testing.assert_close(gqa_decode(q, k, v, scale=0), expected)


def test_explicit_invalid_shape_dtype_gradient_and_window():
    q = torch.ones(1, 3, 2, device="cuda")
    k = torch.ones(1, 2, 3, 2, device="cuda")
    with pytest.raises(ValueError, match="multiple"):
        gqa_decode(q, k, k)
    q = torch.ones(1, 4, 2, device="cuda")
    for window in (0, -1, True):
        with pytest.raises(ValueError, match="sliding_window"):
            gqa_decode(q, k, k, sliding_window=window)
    with pytest.raises(ValueError, match="finite"):
        gqa_decode(q, k, k, scale=float("nan"))
    with pytest.raises(ValueError, match="dtype"):
        gqa_decode(q.double(), k.double(), k.double())
    with pytest.raises(ValueError, match="inference"):
        gqa_decode(q.requires_grad_(), k, k)


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-066 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
