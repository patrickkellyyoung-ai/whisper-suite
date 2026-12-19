"""Independent gated-delta recurrence, state carry and CUDA stream proofs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from atlas.silicon.kernels.deltanet_cu import deltanet_step
from atlas.silicon.nvrtc_driver import get_driver


def _reference(state, q, k, v, alpha, beta):
    """Decay memory before prediction, then add the gated delta correction."""
    decayed = state * alpha[:, None, None]
    predicted = torch.einsum("hrc,hr->hc", decayed, k)
    state = decayed + beta[:, None, None] * k[:, :, None] * (v - predicted)[:, None, :]
    return state, torch.einsum("hrc,hr->hc", state, q)


def test_zero_decay_forgets_previous_state_before_prediction():
    assert torch.cuda.is_available(), "live CUDA required"
    q = torch.tensor([[.25, .75]], device="cuda:0")
    k = torch.tensor([[.6, .8]], device="cuda:0")
    v = torch.tensor([[2., -3.]], device="cuda:0")
    alpha, beta = torch.zeros(1, device="cuda:0"), torch.ones(1, device="cuda:0")
    old = torch.tensor([[[7., 8.], [-3., 4.]]], device="cuda:0")
    empty = torch.zeros_like(old)
    first = deltanet_step(old, q, k, v, alpha, beta)
    second = deltanet_step(empty, q, k, v, alpha, beta)
    torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(old, empty, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_live_sequence_state_and_projection_match_double_recurrence(device):
    generator = torch.Generator().manual_seed(82)
    get_driver()
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for width in (1, 7, 33, 65):
            state = (torch.randn((3, width, width), generator=generator) / width).to(f"cuda:{device}")
            reference = state.cpu().double()
            pointer = state.data_ptr()
            for step in range(9):
                q = torch.randn((3, width), generator=generator) / width**.5
                k = torch.randn((3, width), generator=generator)
                k /= k.norm(dim=-1, keepdim=True)
                v = torch.randn((3, width), generator=generator)
                alpha = torch.tensor([0. if step == 4 else .8, .95, 1.])
                beta = torch.tensor([.25, 0. if step == 5 else .7, 1.])
                reference, expected = _reference(reference, q.double(), k.double(), v.double(),
                                                 alpha.double(), beta.double())
                actual = deltanet_step(state, q.to(state.device), k.to(state.device), v.to(state.device),
                                       alpha.to(state.device), beta.to(state.device))
                assert state.data_ptr() == pointer and actual.device == state.device
                torch.testing.assert_close(actual.cpu().double(), expected, atol=3e-6, rtol=3e-5)
                torch.testing.assert_close(state.cpu().double(), reference, atol=3e-6, rtol=3e-5)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_DELTANET_SEQUENCE_OK device={device} widths=4 recurrent_steps=9 state_and_output_verified=True")


def test_noncontiguous_inputs_and_state_alias_are_snapshotted():
    state = torch.arange(2 * 7 * 7, device="cuda", dtype=torch.float32).reshape(2, 7, 7) / 100
    q, k, v = state[:, 0, :], state[:, :, 1], state[:, 2, :]
    alpha = torch.tensor([.5, 0.], device="cuda")
    beta = torch.tensor([.25, 1.], device="cuda")
    expected_state, expected = _reference(state.cpu().double(), q.cpu().double(), k.cpu().double(),
                                          v.cpu().double(), alpha.cpu().double(), beta.cpu().double())
    actual = deltanet_step(state, q, k, v, alpha, beta)
    torch.testing.assert_close(actual.cpu().double(), expected, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(state.cpu().double(), expected_state, atol=3e-6, rtol=3e-5)


def test_invalid_shapes_dtypes_and_device_fail_before_mutation():
    state = torch.ones((2, 7, 7), device="cuda")
    q, gates = torch.ones((2, 7), device="cuda"), torch.ones(2, device="cuda")
    original = state.clone()
    for args in ((state, q.double(), q, q, gates, gates),
                 (state, q, q[:, :3], q, gates, gates),
                 (state, q, q, q.cpu(), gates, gates),
                 (state.transpose(1, 2), q, q, q, gates, gates),
                 (state, q.clone().requires_grad_(), q, q, gates, gates)):
        with pytest.raises(ValueError):
            deltanet_step(*args)
        torch.testing.assert_close(state, original, atol=0, rtol=0)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-082 acceptance requires live CUDA; no skip or mock")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_082_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
