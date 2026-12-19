"""WHISP-412 acceptance: Bytes sharing rules and mutable write-through views."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_bytes import (  # noqa: E402
    BytesBridgeError, borrow_mutable, from_whisper_bytes, join_bytes,
    slice_bytes, to_whisper_bytes, to_whisper_bytes_result,
)
from whisper_lang.runtime.py_marshal import WBytes, to_python, to_whisper  # noqa: E402
from whisper_lang.vm.bytes_bits import BytesSlice  # noqa: E402


def test_bytes_identity_shared_never_copied():
    src = b"\x00\x01hello\xff"
    result = to_whisper_bytes_result(src)
    assert result.copied is False and result.source_kind == "bytes"
    assert result.value.data is src  # the very same bytes object
    assert from_whisper_bytes(result.value) is src

    slice_src = BytesSlice(b"abc")
    assert to_whisper_bytes(slice_src) is slice_src
    assert from_whisper_bytes(slice_src) is slice_src.data


def test_bytearray_snapshotted():
    buf = bytearray(b"mutable")
    result = to_whisper_bytes_result(buf)
    assert result.copied is True and result.source_kind == "bytearray"
    buf[:] = b"changed"
    assert result.value.data == b"mutable"  # snapshot immune to later writes


def test_memoryview_and_list_inputs():
    buf = bytearray(b"abcdef")
    view = memoryview(buf)[1:4]
    result = to_whisper_bytes_result(view)
    assert result.copied is True and result.value.data == b"bcd"
    from_list = to_whisper_bytes_result([0xCA, 0xFE, 0x00])
    assert from_list.value.data == b"\xca\xfe\x00" and from_list.source_kind == "list"
    with pytest.raises(BytesBridgeError):
        to_whisper_bytes([0, 256])
    with pytest.raises(BytesBridgeError):
        to_whisper_bytes([0, True])
    with pytest.raises(BytesBridgeError):
        to_whisper_bytes("text-not-bytes")


def test_wbytes_marshal_interop():
    wb = WBytes(b"wire")
    result = to_whisper_bytes_result(wb)
    assert result.value.data == b"wire"
    assert from_whisper_bytes(wb) == b"wire"
    # Round-trip through the v1 marshal layer.
    assert to_python(to_whisper(b"ping")) == b"ping"
    assert from_whisper_bytes(to_whisper_bytes(to_python(to_whisper(b"ping")))) == b"ping"


def test_slice_and_join():
    value = to_whisper_bytes(b"0123456789")
    assert slice_bytes(value, 2, 5).data == b"234"
    assert slice_bytes(value, 7).data == b"789"
    joined = join_bytes([value, b"!", BytesSlice(b"?"), WBytes(b".")])
    assert joined.data == b"0123456789!?."
    with pytest.raises(BytesBridgeError, match="part 1"):
        join_bytes([value, 42])  # type: ignore[list-item]


def test_mutable_view_write_through():
    buf = bytearray(b"hello world")
    view = borrow_mutable(buf)
    assert len(view) == 11 and view[0] == ord("h")
    assert view[6:11] == b"world"
    view[0] = ord("H")
    assert buf[0:1] == b"H"  # write-through to the original buffer
    assert view.write(6, b"Whisp") == 5
    assert bytes(buf) == b"Hello Whisp"
    assert view.to_whisper().data == bytes(buf)
    assert view.hex() == bytes(buf).hex()
    view.release()
    with pytest.raises(BytesBridgeError, match="released"):
        view[0]


def test_mutable_view_context_and_guards():
    buf = bytearray(b"data")
    with borrow_mutable(memoryview(buf)) as view:
        view.write(0, BytesSlice(b"DATA"))
        assert bytes(buf) == b"DATA"
    with pytest.raises(BytesBridgeError, match="read-only"):
        borrow_mutable(memoryview(b"immutable"))
    with pytest.raises(BytesBridgeError):
        borrow_mutable(b"plain bytes")
    view2 = borrow_mutable(bytearray(b"ab"))
    with pytest.raises(BytesBridgeError, match="exceeds"):
        view2.write(1, b"too long")
    with pytest.raises(BytesBridgeError):
        view2[0] = 999  # type: ignore[index]
    with pytest.raises(BytesBridgeError, match="does not match"):
        view2[0:2] = b"way-too-long"
    view2.release()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: bytes identity-shared, bytearray snapshotted, mutable views write through")
        print("WHISP-412 PASS: Whisper `Bytes` <-> Python `bytes`/`bytearray`/`memoryview` bridge")
    raise SystemExit(rc)
