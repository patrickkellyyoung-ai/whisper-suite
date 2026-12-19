import struct
from dataclasses import dataclass

import pytest
import wgpu

from whisper_lang.sema.borrows import BorrowError
from whisper_lang.v2_ai.gpu_raii import GPUBufferScope


@pytest.fixture(scope="module")
def device():
    return wgpu.gpu.request_adapter_sync(power_preference="low-power").request_device_sync()


def test_real_gpu_buffer_is_usable_while_borrowed_and_destroyed_on_exit(device):
    lifetime = GPUBufferScope()
    value = device.create_buffer_with_data(data=struct.pack("<I", 37), usage=wgpu.BufferUsage.COPY_SRC)
    destroyed = []

    @dataclass
    class TrackedGPUBuffer:
        buffer: wgpu.GPUBuffer

        def destroy(self):
            self.buffer.destroy()
            destroyed.append(self.buffer)

    with lifetime.scope():
        lifetime.own("value", TrackedGPUBuffer(value))
        with lifetime.borrow("value") as reader, lifetime.borrow("value") as another:
            assert struct.unpack("<I", device.queue.read_buffer(reader.buffer)) == (37,)
            assert reader is another
            with pytest.raises(BorrowError, match="conflicting loan"):
                with lifetime.borrow("value", mutable=True):
                    pytest.fail("A shared loan must prevent an exclusive borrow")
            with pytest.raises(BorrowError, match="cannot assign borrowed"):
                lifetime.move("value")
    assert destroyed == [value]
    with pytest.raises(ValueError, match="not live"):
        with lifetime.borrow("value"):
            pytest.fail("A destroyed binding must not produce a loan")


def test_moved_buffer_survives_and_can_be_read_by_the_new_owner(device):
    lifetime = GPUBufferScope()
    original = device.create_buffer_with_data(data=struct.pack("<I", 9), usage=wgpu.BufferUsage.COPY_SRC)
    with lifetime.scope():
        lifetime.own("old", original)
        with pytest.raises(ValueError, match="aliases a live binding"):
            lifetime.own("alias", original)
        transferred = lifetime.move("old")
        with pytest.raises(ValueError, match="not live"):
            lifetime.move("old")
    try:
        assert struct.unpack("<I", device.queue.read_buffer(transferred)) == (9,)
    finally:
        transferred.destroy()


def test_nested_exception_unwinds_all_buffers_in_reverse_registration_order():
    events = []

    @dataclass
    class Tracked:
        name: str

        def destroy(self):
            events.append(self.name)

    lifetime = GPUBufferScope()
    with pytest.raises(RuntimeError, match="body failed"):
        with lifetime.scope():
            lifetime.own("outer", Tracked("outer"))
            with lifetime.scope():
                lifetime.own("first", Tracked("first"))
                lifetime.own("second", Tracked("second"))
                raise RuntimeError("body failed")
    assert events == ["second", "first", "outer"]
