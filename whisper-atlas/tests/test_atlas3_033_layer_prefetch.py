"""Tests for Async Background Layer Prefetcher (ATLAS3-033-R2)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atlas.native.gguf.layer_prefetch import LayerPrefetcher


def test_background_layer_prefetch():
    loaded_order = []

    def fake_load(idx: int):
        time.sleep(0.01)
        loaded_order.append(idx)
        return {"layer": idx, "weights": [float(idx)] * 4}

    pf = LayerPrefetcher(fake_load, max_workers=2)
    pf.prefetch([0, 1, 2, 3])

    layer0 = pf.get_layer(0)
    layer3 = pf.get_layer(3)
    assert layer0["layer"] == 0
    assert layer3["layer"] == 3

    # On-demand load for un-prefetched layer
    layer5 = pf.get_layer(5)
    assert layer5["layer"] == 5
    assert pf.is_ready(5) is True

    pf.shutdown(wait=True)
    assert set(loaded_order) == {0, 1, 2, 3, 5}


if __name__ == "__main__":
    test_background_layer_prefetch()
    print("ATLAS3-033-R2_PASS: all layer_prefetch tests passed")
