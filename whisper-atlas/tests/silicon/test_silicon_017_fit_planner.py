"""Deterministic byte-accurate tests for safe multi-GPU layer placement."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.fit_planner import DeviceMemory, MiB, plan_layers, plan_model


def test_reserves_headroom_per_gpu_and_spills_without_pooling():
    devices = [DeviceMemory(0, "gpu-a", 8 * MiB, 10 * MiB),
               DeviceMemory(1, "gpu-b", 4 * MiB, 4 * MiB)]
    result = plan_layers([5 * MiB, 3 * MiB, 3 * MiB], devices, reserve_fraction=0.1)
    assert [x["device"] for x in result["placements"]] == ["cuda:0", "cuda:1", "cpu"]
    assert result["devices"][0]["headroom_bytes"] == 2 * MiB
    assert result["cpu_layers"] == [2]


def test_fractional_sizes_zero_devices_and_model_shape():
    devices = [DeviceMemory(0, "small", 5 * MiB, 10 * MiB)]
    result = plan_model(3, 2 * MiB, reserve_fraction=0.2, devices=devices)
    assert result["source"] == "injected" and result["num_layers"] == 3
    assert result["gpu_layer_count"] == 1 and result["cpu_layer_count"] == 2
    cpu = plan_model(2, 1 * MiB, devices=[])
    assert cpu["cpu_layers"] == [0, 1] and not cpu["devices"]


def test_exact_fit_and_deterministic_device_order():
    devices = [DeviceMemory(3, "gpu-c", 6 * MiB, 8 * MiB),
               DeviceMemory(1, "gpu-a", 6 * MiB, 8 * MiB)]
    result = plan_layers([5 * MiB, 5 * MiB], devices, reserve_fraction=0.125)
    assert [x["device"] for x in result["placements"]] == ["cuda:1", "cuda:3"]
    assert all(x["headroom_bytes"] == 0 for x in result["devices"])


def test_invalid_capacity_and_sizes_rejected():
    for factory in (lambda: DeviceMemory(0, "bad", 11, 10),
                    lambda: plan_layers([True], []),
                    lambda: plan_layers([1], [], reserve_fraction=1),
                    lambda: plan_model(-1, 4, devices=[])):
        try:
            factory()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid memory plan input should be rejected")


def main():
    test_reserves_headroom_per_gpu_and_spills_without_pooling()
    test_fractional_sizes_zero_devices_and_model_shape()
    test_exact_fit_and_deterministic_device_order()
    test_invalid_capacity_and_sizes_rejected()
    print("SILICON-017 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
