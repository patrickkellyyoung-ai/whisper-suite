import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.pinned_dma import PinnedError, PinnedPool


def test_async_round_trip_matches_the_host_bytes():
    pool = PinnedPool(slots=2, nbytes=32)
    try:
        slot = pool.checkout()
        payload = bytes(range(32))
        slot.write(payload)
        device = torch.empty(32, dtype=torch.uint8, device="cuda")
        pool.h2d(slot, device.data_ptr(), 32)
        other = pool.checkout()
        pool.d2h(device.data_ptr(), other, 32)
        assert other.read() == payload
        slot.release()
        other.release()
    finally:
        pool.close()


def test_released_slot_is_reused_and_double_release_fails():
    pool = PinnedPool(slots=1, nbytes=8)
    try:
        slot = pool.checkout()
        ptr = slot.ptr
        slot.release()
        try:
            slot.release()
            raise AssertionError("double release")
        except PinnedError as exc:
            assert exc.code == "double"
        again = pool.checkout()
        assert again.ptr == ptr
        again.release()
    finally:
        pool.close()
