"""Real NVRTC causal softmax versus independent double precision reference."""
import pytest
import torch

from atlas.silicon.kernels.softmax_cap_cu import causal_softmax


def _reference(scores, scale=1., softcap=None, query_offset=None, window=None, mask=None):
    q, k = scores.shape[-2:]
    positions = torch.arange(q, device=scores.device) + (k - q if query_offset is None else query_offset)
    keys = torch.arange(k, device=scores.device)
    allowed = keys[None, :] <= positions[:, None]
    if window is not None:
        allowed &= keys[None, :] > positions[:, None] - window
    if mask is not None:
        allowed = allowed & mask
    allowed = allowed & ~torch.isneginf(scores)
    logits = scores.double() * scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits.masked_fill(~allowed, -torch.inf)
    logits = torch.where(allowed.any(-1, keepdim=True), logits, torch.zeros_like(logits))
    return (logits.softmax(-1) * allowed).float()


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_prefill_decode_cap_window_and_stream_on_each_gpu(device):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(61)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for shape in ((2, 3, 7, 7), (2, 1, 1, 1031), (3, 5, 37), (1, 1)):
            scores = torch.randn(shape, generator=generator, device=f"cuda:{device}") * 31
            original = scores.clone()
            for block in (3, 33, 256):
                for cap, window in ((None, None), (30., None), (4.5, 3), (None, 1)):
                    actual = causal_softmax(scores, scale=.125, softcap=cap, window=window, block_size=block)
                    expected = _reference(scores, scale=.125, softcap=cap, window=window)
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                    torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual.sum(-1)))
            torch.testing.assert_close(scores, original, atol=0, rtol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_SOFTMAX_OK device={device} shapes=4 blocks=3 cap_window_modes=4")


def test_broadcast_mask_fully_masked_rows_and_offset():
    assert torch.cuda.device_count() > 0, "live CUDA device required"
    scores = torch.arange(2 * 3 * 4 * 13, device="cuda", dtype=torch.float32).reshape(2, 3, 4, 13)
    mask = torch.ones((2, 1, 4, 13), dtype=torch.bool, device="cuda")
    mask[0, :, 1, :] = False
    mask[:, :, :, 3] = False
    scores[:, :, 2, 1] = -torch.inf
    actual = causal_softmax(scores, query_offset=2, softcap=3., mask=mask)
    expected = _reference(scores, query_offset=2, softcap=3., mask=mask)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.count_nonzero(actual[0, :, 1, :]) == 0
    assert torch.count_nonzero(actual[:, :, :, 3]) == 0
    assert torch.count_nonzero(actual[:, :, 2, 1]) == 0


def test_extreme_logits_nan_and_infinities():
    scores = torch.tensor([[100000., 100001., -100000.], [-torch.inf] * 3,
                           [torch.inf, 1., torch.inf], [float("nan"), 2., 3.]], device="cuda")
    output = causal_softmax(scores, query_offset=3)
    torch.testing.assert_close(output[0], scores[0].softmax(-1))
    assert torch.count_nonzero(output[1]) == 0
    torch.testing.assert_close(output[2].cpu(), torch.tensor([.5, 0., .5]))
    assert torch.isnan(output[3]).all()
    capped = causal_softmax(scores[:3], query_offset=3, softcap=30.)
    torch.testing.assert_close(capped, _reference(scores[:3], query_offset=3, softcap=30.))
    assert torch.isfinite(capped).all()


def test_validation_and_empty_batches():
    values = torch.ones((2, 3), device="cuda")
    for key, value in (("softcap", 0), ("softcap", float("inf")), ("scale", -1.),
                       ("scale", 1e-100), ("scale", True), ("window", 0),
                       ("query_offset", -1), ("block_size", 1025)):
        with pytest.raises(ValueError):
            causal_softmax(values, **{key: value})
    for tensor in (values.cpu(), values.double(), values.t(), values.flatten()):
        with pytest.raises(ValueError):
            causal_softmax(tensor)
    with pytest.raises(ValueError):
        causal_softmax(values, mask=torch.ones((2, 3), device="cuda"))
    with pytest.raises((ValueError, RuntimeError)):
        causal_softmax(values, mask=torch.ones((4, 3), dtype=torch.bool, device="cuda"))
    with pytest.raises(ValueError):
        causal_softmax(torch.empty((3, 2), device="cuda"))
    with pytest.raises(ValueError):
        causal_softmax(torch.empty((3, 0), device="cuda"))
    assert causal_softmax(torch.empty((0, 2, 3), device="cuda")).shape == (0, 2, 3)
