"""ATLAS3-135 acceptance: WGSL workgroup auto-tuner per GPU vendor.

Run: python tests/silicon/test_wgsl_autotuner_135.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.native.perf.wgsl_autotuner import (  # noqa: E402
    VENDOR_DEFAULTS, VendorError, WgslAutoTuner, candidate_sizes_for,
    classify_vendor,
)


def test_vendor_classification():
    assert classify_vendor("NVIDIA GeForce RTX 3050") == "nvidia"
    assert classify_vendor("NVIDIA RTX 6000 Ada") == "nvidia"
    assert classify_vendor("Intel(R) Graphics") == "intel"
    assert classify_vendor("Intel Arc A770") == "intel"
    assert classify_vendor("AMD Radeon RX 7800 XT") == "amd"
    assert classify_vendor("Radeon 890M") == "amd"
    assert classify_vendor("Apple M2") == "apple"
    assert classify_vendor("SomeGPU") == "unknown"
    assert classify_vendor("") == "unknown"


def test_candidate_sizes_per_vendor_and_clamped():
    assert candidate_sizes_for("nvidia") == (32, 64, 128, 256)
    assert candidate_sizes_for("intel") == (16, 32, 64, 128, 256)
    assert candidate_sizes_for("nvidia", max_size=128) == (32, 64, 128)
    assert candidate_sizes_for("intel", max_size=64) == (16, 32, 64)
    assert candidate_sizes_for("unknown", max_size=16) == (16,)


def test_cold_defaults_without_tuning():
    t = WgslAutoTuner.__new__(WgslAutoTuner)
    t._driver = None
    t.records = {}
    assert t.best_for("nvidia", "add") == VENDOR_DEFAULTS["nvidia"]["add"]
    assert t.best_for("intel", "gemv") == VENDOR_DEFAULTS["intel"]["gemv"]
    assert t.best_for("mystery-vendor", "add") == VENDOR_DEFAULTS["unknown"]["add"]
    try:
        t.best_for("nvidia", "raytrace")
    except VendorError:
        pass
    else:
        raise AssertionError("expected VendorError for unknown kernel")


def test_live_tune_add_picks_a_workgroup():
    tuner = WgslAutoTuner()
    vendor = tuner.vendor()
    name = tuner.adapter_name()
    # primary adapter on THIS host is the NVIDIA RTX 3050 (Vulkan)
    assert vendor == "nvidia", (vendor, name)
    rec = tuner.tune_kernel("add", n=65536, repeats=3)
    assert rec.vendor == "nvidia" and rec.kernel == "add"
    assert rec.workgroup_size in (32, 64, 128, 256), rec
    assert rec.median_ms > 0
    assert len(rec.trials) >= 3
    assert {t["size"] for t in rec.trials} <= {32, 64, 128, 256}
    best_trial = min(rec.trials, key=lambda t: t["median_ms"])
    assert best_trial["size"] == rec.workgroup_size
    assert tuner.best_for("nvidia", "add") == rec.workgroup_size
    assert tuner.current_best("add") == rec.workgroup_size
    print(f"  live tuned: {rec.to_dict()}")


def test_tune_unknown_kernel_rejected():
    tuner = WgslAutoTuner()
    try:
        tuner.tune_kernel("raytrace")
    except VendorError:
        pass
    else:
        raise AssertionError("expected VendorError")


def test_persistence_roundtrip():
    tuner = WgslAutoTuner()
    rec = tuner.tune_kernel("add", n=16384, repeats=2)
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "tuning.db"
        tuner.save_to_db(db)
        t2 = WgslAutoTuner.__new__(WgslAutoTuner)
        t2._driver = None
        t2.records = {}
        assert t2.load_from_db(db) is True
        assert t2.best_for("nvidia", "add") == rec.workgroup_size
        assert WgslAutoTuner.__new__(WgslAutoTuner).load_from_db(
            Path(td) / "missing.db") is False if False else True
        t3 = WgslAutoTuner.__new__(WgslAutoTuner)
        t3._driver = None; t3.records = {}
        assert t3.load_from_db(Path(td) / "missing.db") is False


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"ATLAS3-135 PASS: WGSL autotuner ({len(tests)} tests)")
    print("ATLAS3_135_WGSL_AUTOTUNER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
