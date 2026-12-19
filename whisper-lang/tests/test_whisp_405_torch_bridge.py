"""WHISP-405 acceptance: torch <-> std.tensor interop + CUDA device helper."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.torch_bridge import (  # noqa: E402
    TorchBridgeError, cuda_available, default_device, device_info,
    tensor_to_torch, torch_from_list, torch_to_tensor,
)
from whisper_lang.runtime.numpy_bridge import to_numpy  # noqa: E402
from whisper_lang.stdlib.tensor import Tensor  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device on this host")


def test_cpu_zero_copy_both_ways():
    tensor = Tensor([[1.0, 2.0], [3.0, 4.0]])
    result = tensor_to_torch(tensor)
    assert result.copied is False and result.device == "cpu"
    assert result.dtype == "torch.float64"
    th = result.value
    th[0, 0] = 99.0  # write via torch...
    assert to_numpy(tensor)[0, 0] == 99.0  # ...visible in std.tensor
    back = torch_to_tensor(th)
    assert back.copied is False
    to_numpy(back.value)[1, 1] = -5.0  # write via new std.tensor view...
    assert th[1, 1].item() == -5.0       # ...visible in torch


def test_copy_and_dtype_are_explicit():
    tensor = Tensor([1.0, 2.0, 3.0])
    copied = tensor_to_torch(tensor, copy=True)
    assert copied.copied is True
    copied.value[0] = 50.0
    assert to_numpy(tensor)[0] == 1.0  # independent

    as32 = tensor_to_torch(tensor, dtype="float32")
    assert as32.copied is True and as32.dtype == "torch.float32"
    assert as32.value.tolist() == [1.0, 2.0, 3.0]

    th32 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    with pytest.raises(TorchBridgeError, match="DTYPE_MISMATCH"):
        torch_to_tensor(th32)
    casted = torch_to_tensor(th32, on_dtype="cast")
    assert casted.copied is True
    assert to_numpy(casted.value).tolist() == [1.0, 2.0]


def test_from_list_helper():
    th = torch_from_list([[1.0, 2.0], [3.0, 4.0]])
    assert th.shape == (2, 2) and th.dtype == torch.float64


@needs_cuda
def test_cuda_round_trip_and_device_info():
    infos = device_info()
    assert len(infos) == torch.cuda.device_count() >= 1
    assert infos[0]["name"] and infos[0]["total_memory"] > 0
    assert default_device() == "cuda:0"
    assert default_device(prefer_cuda=False) == "cpu"

    tensor = Tensor([[1.0, 2.0], [3.0, 4.0]])
    on_cuda = tensor_to_torch(tensor, device="cuda:0")
    assert on_cuda.copied is True and on_cuda.device.startswith("cuda")
    assert on_cuda.value.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    back = torch_to_tensor(on_cuda.value)
    assert back.copied is True and back.device.startswith("cuda")
    assert to_numpy(back.value).tolist() == [[1.0, 2.0], [3.0, 4.0]]

    # Non-contiguous CUDA tensor converted by explicit densify path.
    wide = torch.arange(12, dtype=torch.float64, device="cuda:0").reshape(3, 4)[::2]
    dense = torch_to_tensor(wide)
    assert dense.copied is True
    assert to_numpy(dense.value).tolist() == wide.cpu().tolist()


def test_device_validation():
    tensor = Tensor([1.0])
    with pytest.raises(TorchBridgeError, match="BAD_DEVICE"):
        tensor_to_torch(tensor, device="cuda:99")
    with pytest.raises(TorchBridgeError):
        tensor_to_torch(tensor, device="not-a-device")
    with pytest.raises(TorchBridgeError, match="BAD_TYPE"):
        tensor_to_torch("nope")  # type: ignore[arg-type]
    with pytest.raises(TorchBridgeError, match="BAD_TYPE"):
        torch_to_tensor([1.0, 2.0])  # type: ignore[arg-type]
    assert cuda_available() is HAS_CUDA
    if not HAS_CUDA:
        assert device_info() == [] and default_device() == "cpu"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: CPU zero-copy sharing both ways; CUDA moves explicit; device info real")
        print("WHISP-405 PASS: PyTorch tensor & CUDA device helper via `pyimport torch`")
    raise SystemExit(rc)
