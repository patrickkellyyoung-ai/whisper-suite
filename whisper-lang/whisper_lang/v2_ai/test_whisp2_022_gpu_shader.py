import numpy as np
import pytest
import wgpu

from whisper_lang.v2_ai.ex_gpu_shader import rmsnorm_matvec


@pytest.fixture(scope="module")
def device():
    return wgpu.gpu.request_adapter_sync(power_preference="low-power").request_device_sync()


def test_gpu_matches_numpy_past_workgroup_boundary(device):
    rng = np.random.default_rng(42)
    x, g, w = rng.normal(size=7), rng.normal(size=7), rng.normal(size=(67, 7))
    epsilon = 0.05
    expected = w @ (x * g / np.sqrt(np.mean(x ** 2) + epsilon))
    np.testing.assert_allclose(rmsnorm_matvec(device, x, g, w, epsilon=epsilon), expected,
                               rtol=2e-6, atol=2e-6)


def test_zero_input_is_finite_and_invalid_host_arguments_are_rejected(device):
    x, g, w = np.zeros(3), np.ones(3), np.eye(3)
    np.testing.assert_array_equal(rmsnorm_matvec(device, x, g, w), x)
    with pytest.raises(ValueError, match="nonempty M-by-N weights"):
        rmsnorm_matvec(device, x, g, np.ones((3, 4)))
    with pytest.raises(ValueError, match="epsilon"):
        rmsnorm_matvec(device, x, g, w, epsilon=0)
