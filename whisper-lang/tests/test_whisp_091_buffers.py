import ctypes
import gc
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.buffers import BufferError_, ByteBuffer, StructLayout


def test_owned_native_storage_matches_ffi_and_bounds_checked_views():
    buffer = ByteBuffer(32, alignment=64)
    assert buffer.address % 64 == 0
    buffer.write(3, b"whisper")
    assert ctypes.string_at(buffer.address + 3, 7) == b"whisper"
    view = buffer.view(3, 7)
    view[0] = ord("W")
    assert buffer.read(3, 7) == b"Whisper"
    del buffer
    gc.collect()
    view[1] = ord("H")
    assert bytes(view) == b"WHisper"


def test_read_write_reject_out_of_bounds_without_partial_mutation():
    buffer = ByteBuffer(8)
    buffer.write(0, b"abcdefgh")
    for operation in (
        lambda: buffer.write(7, b"XX"),
        lambda: buffer.read(7, 2),
        lambda: buffer.view(9, 0),
        lambda: buffer.read(-1, 1),
        lambda: buffer.write(True, b"X"),
    ):
        with pytest.raises(BufferError_):
            operation()
        assert buffer.read(0, 8) == b"abcdefgh"
    assert buffer.read(8, 0) == b""
    assert ByteBuffer(0).read(0, 0) == b""


def test_native_struct_offsets_and_bytes_match_independent_ctypes_layout():
    class Native(ctypes.LittleEndianStructure):
        _fields_ = [("tag", ctypes.c_uint8), ("count", ctypes.c_uint32), ("value", ctypes.c_double)]

    layout = StructLayout([("tag", "B"), ("count", "I"), ("value", "d")])
    expected = Native(7, 0xAABBCCDD, 3.25)
    buffer = ByteBuffer(layout.size * 2)
    values = {"tag": 7, "count": 0xAABBCCDD, "value": 3.25}
    layout.pack_into(buffer, layout.size, values)
    assert [(field.name, field.offset) for field in layout.fields] == [
        (name, getattr(Native, name).offset) for name in values
    ]
    assert layout.size == ctypes.sizeof(Native)
    assert buffer.read(layout.size, layout.size) == bytes(expected)
    assert layout.unpack_from(buffer, layout.size) == values
    assert buffer.read(0, layout.size) == bytes(layout.size)


def test_big_endian_layout_has_explicit_padding_and_signed_float_round_trip():
    layout = StructLayout([("flag", "B"), ("small", "h"), ("large", "Q"), ("real", "f")],
                          byteorder=">", alignment=16)
    values = {"flag": 9, "small": -123, "large": 0x123456789ABCDEF0, "real": 1.25}
    packed = layout.pack(values)
    expected = bytearray(32)
    struct.pack_into(">B", expected, 0, 9)
    struct.pack_into(">h", expected, 2, -123)
    struct.pack_into(">Q", expected, 8, 0x123456789ABCDEF0)
    struct.pack_into(">f", expected, 16, 1.25)
    assert packed == bytes(expected)
    assert layout.unpack(packed) == values


def test_alignment_and_short_buffer_fail_before_any_struct_write():
    layout = StructLayout([("number", "I"), ("byte", "B")])
    buffer = ByteBuffer(16)
    buffer.write(0, b"x" * 16)
    for offset, code in ((1, "ALIGNMENT"), (12, "BOUNDS")):
        with pytest.raises(BufferError_) as caught:
            layout.pack_into(buffer, offset, {"number": 12, "byte": 3})
        assert caught.value.code == code
        assert buffer.read(0, 16) == b"x" * 16
        with pytest.raises(BufferError_):
            layout.unpack_from(buffer, offset)


def test_invalid_values_do_not_partially_write_earlier_fields():
    layout = StructLayout([("number", "I"), ("byte", "B")])
    buffer = ByteBuffer(layout.size)
    buffer.write(0, b"x" * layout.size)
    with pytest.raises(BufferError_) as caught:
        layout.pack_into(buffer, 0, {"number": 12, "byte": 256})
    assert caught.value.code == "PACK"
    assert buffer.read(0, layout.size) == b"x" * layout.size
    with pytest.raises(BufferError_, match="exactly"):
        layout.unpack(bytes(layout.size - 1))
    with pytest.raises(BufferError_):
        layout.pack({"number": 12})


@pytest.mark.parametrize("fields", [[], [("x", "I"), ("x", "B")], [("x", "4s")], [("", "I")]])
def test_invalid_layouts_fail_explicitly(fields):
    with pytest.raises(BufferError_) as caught:
        StructLayout(fields)
    assert caught.value.code == "LAYOUT"


@pytest.mark.parametrize("alignment", [0, 3, -1, True])
def test_invalid_alignment_is_rejected(alignment):
    with pytest.raises(BufferError_):
        ByteBuffer(8, alignment)
    with pytest.raises(BufferError_):
        StructLayout([("x", "I")], alignment=alignment)


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_091_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
