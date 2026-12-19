"""Tests for the first-run setup wizard (APEX2-110)."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import setup_wizard as sw  # noqa: E402


def probe(**facts):
    base = {"gpu_name": None, "vram_gb": 0.0, "ram_gb": 32.0}
    base.update(facts)
    return lambda: base


# ---- read_hardware ----------------------------------------------------------

def test_read_hardware_happy_path():
    hw = sw.read_hardware(probe(gpu_name="RTX 3050", vram_gb=8.0, ram_gb=32.0))
    assert hw == sw.Hardware("RTX 3050", 8.0, 32.0)


def test_read_hardware_requires_ram():
    with pytest.raises(sw.SetupError, match="ram_gb"):
        sw.read_hardware(lambda: {"vram_gb": 8.0})


def test_read_hardware_rejects_negative():
    with pytest.raises(sw.SetupError, match="negative"):
        sw.read_hardware(probe(vram_gb=-1.0))


def test_read_hardware_rejects_bool_number():
    with pytest.raises(sw.SetupError):
        sw.read_hardware(probe(ram_gb=True))


def test_read_hardware_rejects_non_string_gpu():
    with pytest.raises(sw.SetupError, match="gpu_name"):
        sw.read_hardware(probe(gpu_name=3))


def test_read_hardware_rejects_non_mapping_probe():
    with pytest.raises(sw.SetupError):
        sw.read_hardware(lambda: ["nope"])


# ---- recommend_tier -----------------------------------------------------------

@pytest.mark.parametrize("vram,expected", [
    (8.0, "tiny-4b"),     # usable 6.4 < 8
    (10.0, "small-9b"),   # usable 8.0 >= 8
    (16.0, "medium-14b"), # usable 12.8 >= 12
    (32.0, "large-32b"),  # usable 25.6 >= 24
    (2.0, None),          # usable 1.6 < 4
])
def test_gpu_tier_thresholds(vram, expected):
    assert sw.recommend_tier(sw.Hardware("g", vram, 32.0)) == expected


def test_headroom_is_applied():
    # 30 GB raw would clear 24 GB, but 20% headroom leaves 24.0 exactly
    assert sw.recommend_tier(sw.Hardware("g", 30.0, 32.0)) == "large-32b"
    assert sw.recommend_tier(sw.Hardware("g", 29.0, 32.0)) == "medium-14b"


def test_cpu_with_plenty_ram_gets_small_tier():
    assert sw.recommend_tier(sw.Hardware(None, 0.0, 32.0)) == "small-9b"


def test_cpu_low_ram_gets_tiny_tier():
    assert sw.recommend_tier(sw.Hardware(None, 0.0, 10.0)) == "tiny-4b"


def test_cpu_very_low_ram_gets_nothing():
    assert sw.recommend_tier(sw.Hardware(None, 0.0, 4.0)) is None


# ---- choose_provider ---------------------------------------------------------

def test_local_preferred_when_tier_fits():
    provider, cloud, reason = sw.choose_provider("small-9b", allowed_cloud=["anthropic"])
    assert provider == "local"
    assert cloud is None
    assert "small-9b" in reason


def test_cloud_used_only_when_enabled():
    provider, cloud, _ = sw.choose_provider(None, allowed_cloud=["anthropic"])
    assert provider == "cloud"
    assert cloud == "anthropic"


def test_no_tier_and_no_cloud_is_an_error():
    with pytest.raises(sw.SetupError, match="no cloud provider"):
        sw.choose_provider(None, allowed_cloud=[])


def test_blank_cloud_entries_ignored():
    with pytest.raises(sw.SetupError):
        sw.choose_provider(None, allowed_cloud=["", ""])


# ---- run_wizard --------------------------------------------------------------

def test_wizard_local_gpu_config():
    cfg = sw.run_wizard(probe(gpu_name="RTX 3050", vram_gb=8.0, ram_gb=32.0))
    assert cfg.tier == "tiny-4b"
    assert cfg.provider == "local"
    assert cfg.cloud_provider is None
    assert any("RTX 3050" in n for n in cfg.notes)


def test_wizard_falls_back_to_cloud_when_hardware_too_weak():
    cfg = sw.run_wizard(probe(vram_gb=2.0, ram_gb=4.0), allowed_cloud=["openai-compatible"])
    assert cfg.tier is None
    assert cfg.provider == "cloud"
    assert cfg.cloud_provider == "openai-compatible"


def test_wizard_errors_when_weak_and_no_cloud():
    with pytest.raises(sw.SetupError):
        sw.run_wizard(probe(vram_gb=2.0, ram_gb=4.0))


def test_wizard_notes_cpu_only_machine():
    cfg = sw.run_wizard(probe(ram_gb=32.0))
    assert any("no GPU" in n for n in cfg.notes)


def test_config_serialises_to_stable_json():
    cfg = sw.run_wizard(probe(gpu_name="g", vram_gb=16.0, ram_gb=32.0))
    data = json.loads(cfg.to_json())
    assert data["tier"] == "medium-14b"
    assert data["provider"] == "local"
    assert cfg.to_json() == sw.run_wizard(
        probe(gpu_name="g", vram_gb=16.0, ram_gb=32.0)).to_json()


# ---- validate ----------------------------------------------------------------

def test_validate_rejects_unknown_provider():
    with pytest.raises(sw.SetupError):
        sw.validate(sw.SetupConfig("tiny-4b", "satellite", None))


def test_validate_local_needs_tier():
    with pytest.raises(sw.SetupError, match="tier"):
        sw.validate(sw.SetupConfig(None, "local", None))


def test_validate_local_must_not_name_cloud():
    with pytest.raises(sw.SetupError):
        sw.validate(sw.SetupConfig("tiny-4b", "local", "anthropic"))


def test_validate_cloud_needs_name():
    with pytest.raises(sw.SetupError):
        sw.validate(sw.SetupConfig(None, "cloud", None))


def test_validate_accepts_good_configs():
    sw.validate(sw.SetupConfig("small-9b", "local", None))
    sw.validate(sw.SetupConfig(None, "cloud", "anthropic"))


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-110-R2 PASS")
    raise SystemExit(code)
