"""WHISP-404 acceptance: zero-copy NumPy <-> std.tensor sharing & policies."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.numpy_bridge import (  # noqa: E402
    NumpyBridgeError, buffer_info, from_numpy, shares_memory, to_numpy,
    wrap_buffer,
)
from whisper_lang.stdlib.tensor import Tensor  # noqa: E402


def test_float64_c_contiguous_is_truly_zero_copy():
    arr = np.arange(6, dtype=np.float64).reshape(2, 3)
    result = from_numpy(arr)
    assert result.copied is False and result.layout == "C-contiguous"
    tensor = result.tensor
    assert tensor.shape == (2, 3)
    # Mutation visibility in BOTH directions proves shared memory.
    arr[0, 0] = 99.0
    assert to_numpy(tensor)[0, 0] == 99.0
    assert list(tensor.buffer()) == [99.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    back = to_numpy(tensor)
    assert shares_memory(arr, back) and shares_memory(arr, tensor)
    back[1, 2] = -7.0
    assert arr[1, 2] == -7.0


def test_to_numpy_copy_is_independent():
    tensor = Tensor([[1.0, 2.0], [3.0, 4.0]])
    shared = to_numpy(tensor)
    copied = to_numpy(tensor, copy=True)
    assert not shares_memory(shared, copied)
    copied[0, 0] = 100.0
    assert to_numpy(tensor)[0, 0] == 1.0
    shared[0, 1] = 22.0
    assert copied[0, 1] == 2.0


def test_dtype_policy_error_then_cast():
    arr32 = np.array([1, 2, 3], dtype=np.float32)
    with pytest.raises(NumpyBridgeError, match="DTYPE_MISMATCH"):
        from_numpy(arr32)
    result = from_numpy(arr32, on_dtype="cast")
    assert result.copied is True and result.source_dtype == "float32"
    assert to_numpy(result.tensor).tolist() == [1.0, 2.0, 3.0]
    ints = np.array([4, 5], dtype=np.int64)
    with pytest.raises(NumpyBridgeError):
        from_numpy(ints)
    assert to_numpy(from_numpy(ints, on_dtype="cast").tensor).tolist() == [4.0, 5.0]


def test_layout_policy_error_then_copy():
    base = np.arange(12, dtype=np.float64).reshape(3, 4)
    view = base[::2, :]  # non-contiguous rows view
    assert not view.flags["C_CONTIGUOUS"]
    with pytest.raises(NumpyBridgeError, match="NON_CONTIGUOUS"):
        from_numpy(view, on_layout="error")
    result = from_numpy(view)  # default policy: copy/densify
    assert result.copied is True and result.layout == "non-contiguous"
    assert to_numpy(result.tensor).tolist() == view.tolist()
    assert not shares_memory(view, result.tensor)


def test_wrap_buffer_and_buffer_info():
    import array as array_mod
    buf = array_mod.array("d", [1.0, 2.0, 3.0, 4.0])
    result = wrap_buffer(memoryview(buf), (2, 2))
    assert result.copied is False
    buf[0] = 9.0  # write through the original buffer...
    assert to_numpy(result.tensor)[0, 0] == 9.0  # ...visible in the tensor
    info = buffer_info(result.tensor)
    assert info["kind"] == "tensor" and info["shape"] == (2, 2)
    assert info["dtype"] == "float64" and info["nbytes"] == 32
    arr_info = buffer_info(np.zeros((2, 2), dtype=np.float32))
    assert arr_info["dtype"] == "float32" and arr_info["c_contiguous"] is True
    with pytest.raises(NumpyBridgeError):
        wrap_buffer(memoryview(buf), (3, 3))  # buffer too small
    with pytest.raises(NumpyBridgeError):
        wrap_buffer(memoryview(buf), (2, 2), dtype="float32")


def test_scalar_and_empty_arrays():
    scalar = from_numpy(np.array(2.5))
    assert scalar.tensor.shape == ()
    assert to_numpy(scalar.tensor).item() == 2.5
    empty = from_numpy(np.empty((0, 3)))
    assert empty.tensor.shape == (0, 3) and empty.tensor.size == 0
    assert shares_memory(empty.tensor, np.empty((0, 3))) is False


def test_bad_inputs():
    with pytest.raises(NumpyBridgeError, match="BAD_POLICY"):
        from_numpy(np.zeros(2), on_dtype="ignore")
    with pytest.raises(NumpyBridgeError, match="BAD_TYPE"):
        to_numpy("not a tensor")  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: float64 zero-copy both ways; dtype/layout policies explicit; sharing proven")
        print("WHISP-404 PASS: NumPy array <-> `std.tensor` zero-copy buffer interop")
    raise SystemExit(rc)
