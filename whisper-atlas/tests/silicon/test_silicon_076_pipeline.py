"""Real CUDA0 -> CUDA1 layer-split math and staged activation transfer."""
import math

import pytest
import torch

from atlas.silicon.kernels.rmsnorm_cu import rms_norm
from atlas.silicon.kernels.swiglu_cu import swiglu
from atlas.silicon.pipeline_split import LayerSplitExecutor


def _layers():
    w0 = torch.linspace(.25, 1.25, 37, device="cuda:0")
    w1 = torch.linspace(-.5, .5, 37, device="cuda:1")
    projection = torch.linspace(-1., 1., 37 * 7, device="cuda:1").reshape(37, 7)
    layers = (
        lambda x: rms_norm(x, w0),
        lambda x: swiglu(x, torch.ones_like(x)),
        lambda x: rms_norm(x, w1, gemma=True),
        lambda x: x @ projection,
    )
    return layers, w0, w1, projection


def _cpu_reference(x, w0, w1, projection):
    y = x.cpu().double()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * w0.cpu().double()
    y = y / (1 + torch.exp(-y))
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * (1 + w1.cpu().double())
    return y @ projection.cpu().double()


@pytest.mark.parametrize("force_staged", (False, True))
def test_native_two_gpu_pipeline_microbatches_and_cpu_oracle(force_staged):
    assert torch.cuda.device_count() >= 2, "two live GPUs required"
    layers, w0, w1, projection = _layers()
    executor = LayerSplitExecutor(layers, (0, 0, 1, 1), force_staged=force_staged)
    x = torch.linspace(-2., 3., 11 * 37).reshape(11, 37)
    reference = _cpu_reference(x, w0, w1, projection)
    for size in (1, 4, 50):
        result = executor.run(x, microbatch_size=size)
        assert result.output.device == torch.device("cuda", 1)
        assert result.microbatches == math.ceil(len(x) / size)
        assert len(result.transfers) == 2 * result.microbatches
        assert all(t.num_bytes > 0 and math.isfinite(t.elapsed_ms) and t.elapsed_ms >= 0
                   for t in result.transfers)
        cross = [t for t in result.transfers if t.src_device == "cuda:0"]
        assert len(cross) == result.microbatches
        assert all(t.mode in ("p2p", "staged_host") for t in cross)
        if force_staged:
            assert all(t.mode == "staged_host" for t in cross)
        torch.testing.assert_close(result.output.cpu().double(), reference, rtol=2e-5, atol=1e-5)
    print(f"REAL_TWO_GPU_PIPELINE_OK force_staged={force_staged} microbatch_sizes=3 "
          f"output_device={result.output.device} cross_transfer_modes={[t.mode for t in cross]}")


def test_nondefault_streams_device_restoration_and_placed_modules():
    assert torch.cuda.device_count() >= 2
    first = torch.nn.Linear(7, 13).to("cuda:0").eval()
    second = torch.nn.Linear(13, 5).to("cuda:1").eval()
    first_stream, second_stream = torch.cuda.Stream(device=0), torch.cuda.Stream(device=1)
    first_stream.wait_stream(torch.cuda.current_stream(0))
    second_stream.wait_stream(torch.cuda.current_stream(1))
    with torch.inference_mode(), torch.cuda.stream(first_stream), torch.cuda.stream(second_stream):
        x = torch.linspace(-1., 1., 9 * 7, device="cuda:0").reshape(9, 7)
        original_device = torch.cuda.current_device()
        result = LayerSplitExecutor((first, second), (0, 1)).run(x, microbatch_size=4)
        assert torch.cuda.current_device() == original_device
        expected = x.cpu().double() @ first.weight.cpu().double().T + first.bias.cpu().double()
        expected = expected @ second.weight.cpu().double().T + second.bias.cpu().double()
        torch.testing.assert_close(result.output.cpu().double(), expected, rtol=2e-5, atol=2e-6)


def test_bad_plan_or_callback_fails_explicitly():
    with pytest.raises(ValueError, match="nonempty"):
        LayerSplitExecutor((), ())
    with pytest.raises(ValueError, match="live CUDA"):
        LayerSplitExecutor((lambda x: x,), (torch.cuda.device_count(),))
    with pytest.raises(ValueError, match="already"):
        LayerSplitExecutor((torch.nn.Linear(3, 3).cuda(0),), (1,))
    x = torch.ones((3, 7), device="cuda:0")
    executor = LayerSplitExecutor((lambda x: x.cpu(),), (0,))
    with pytest.raises(ValueError, match="must return"):
        executor.run(x)
    executor = LayerSplitExecutor((lambda x: x[:1],), (0,))
    with pytest.raises(ValueError, match="leading"):
        executor.run(x)
    with pytest.raises(ValueError, match="microbatch_size"):
        executor.run(x, microbatch_size=0)
