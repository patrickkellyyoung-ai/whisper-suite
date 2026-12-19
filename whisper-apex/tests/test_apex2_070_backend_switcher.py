"""Tests for APEX2-070-R2: backend mode switcher (native / legacy / cloud)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.atlas_v3.backend_switcher import (  # noqa: E402
    ERR_CLOUD_NOT_ENABLED,
    ERR_NO_FALLBACK,
    ERR_UNAVAILABLE,
    ERR_UNKNOWN_MODE,
    FALLBACK_ORDER,
    MODE_CLOUD,
    MODE_LEGACY,
    MODE_NATIVE,
    BackendError,
    BackendSwitcher,
    legacy_probe,
    native_silicon_probe,
)


def probes(native=True, legacy=True, cloud=True):
    def mk(ok, label):
        return lambda: (ok, label if ok else f"{label} down")

    return {
        MODE_NATIVE: mk(native, "native ok"),
        MODE_LEGACY: mk(legacy, "legacy ok"),
        MODE_CLOUD: mk(cloud, "cloud ok"),
    }


def test_switch_to_available_native_sets_mode():
    sw = BackendSwitcher(probes(), initial=None)
    assert sw.switch(MODE_NATIVE) == MODE_NATIVE
    assert sw.mode == MODE_NATIVE


def test_switch_to_unavailable_backend_is_refused_and_mode_unchanged():
    sw = BackendSwitcher(probes(native=False), initial=None)
    sw.switch(MODE_LEGACY)
    with pytest.raises(BackendError) as e:
        sw.switch(MODE_NATIVE)
    assert e.value.code == ERR_UNAVAILABLE
    assert sw.mode == MODE_LEGACY


def test_cloud_is_refused_by_default_even_when_reachable():
    sw = BackendSwitcher(probes(), cloud_enabled=False)
    with pytest.raises(BackendError) as e:
        sw.switch(MODE_CLOUD)
    assert e.value.code == ERR_CLOUD_NOT_ENABLED
    assert sw.mode is None


def test_cloud_works_once_explicitly_enabled():
    sw = BackendSwitcher(probes(), cloud_enabled=False)
    sw.enable_cloud(True)
    sw.switch(MODE_CLOUD)
    assert sw.mode == MODE_CLOUD


def test_disabling_cloud_does_not_drop_current_mode_but_blocks_new_switch():
    sw = BackendSwitcher(probes(), cloud_enabled=True)
    sw.switch(MODE_CLOUD)
    sw.enable_cloud(False)
    assert sw.mode == MODE_CLOUD
    with pytest.raises(BackendError) as e:
        sw.switch(MODE_CLOUD)
    assert e.value.code == ERR_CLOUD_NOT_ENABLED


def test_unknown_mode_is_rejected():
    sw = BackendSwitcher(probes())
    with pytest.raises(BackendError) as e:
        sw.switch("quantum")
    assert e.value.code == ERR_UNKNOWN_MODE


def test_missing_probe_is_rejected_at_construction():
    partial = probes()
    del partial[MODE_LEGACY]
    with pytest.raises(BackendError) as e:
        BackendSwitcher(partial)
    assert e.value.code == ERR_UNKNOWN_MODE


def test_fallback_picks_first_available_in_priority_order():
    sw = BackendSwitcher(probes(native=False), cloud_enabled=True)
    assert sw.fallback() == MODE_LEGACY
    assert sw.mode == MODE_LEGACY


def test_fallback_skips_the_mode_being_avoided():
    sw = BackendSwitcher(probes(), cloud_enabled=True)
    sw.switch(MODE_NATIVE)
    assert sw.fallback(avoid=MODE_NATIVE) == MODE_LEGACY


def test_fallback_never_chooses_cloud_unless_enabled():
    sw = BackendSwitcher(probes(native=False, legacy=False), cloud_enabled=False)
    with pytest.raises(BackendError) as e:
        sw.fallback()
    assert e.value.code == ERR_NO_FALLBACK


def test_fallback_reaches_cloud_when_it_is_the_only_option_and_enabled():
    sw = BackendSwitcher(probes(native=False, legacy=False), cloud_enabled=True)
    assert sw.fallback() == MODE_CLOUD


def test_every_decision_is_logged_in_order():
    sw = BackendSwitcher(probes(native=False), cloud_enabled=False)
    with pytest.raises(BackendError):
        sw.switch(MODE_NATIVE)
    sw.switch(MODE_LEGACY)
    kinds = [(e.to_mode, e.outcome) for e in sw.log]
    assert kinds == [(MODE_NATIVE, "refused"), (MODE_LEGACY, "switched")]


def test_status_reports_cloud_as_disabled_by_policy():
    sw = BackendSwitcher(probes(), cloud_enabled=False)
    status = sw.status()
    assert status[MODE_CLOUD] == (False, "cloud disabled by policy")
    assert status[MODE_NATIVE][0] is True


def test_fallback_order_constant_puts_native_first_cloud_last():
    assert FALLBACK_ORDER == (MODE_NATIVE, MODE_LEGACY, MODE_CLOUD)


def test_real_legacy_probe_reports_this_host():
    ok, reason = legacy_probe()
    assert isinstance(ok, bool) and reason


def test_real_native_probe_matches_host_architecture():
    import platform
    ok, reason = native_silicon_probe()
    assert ok == (platform.machine().lower() in ("arm64", "aarch64"))
    assert platform.machine().lower() in reason.lower() or "not an arm" in reason.lower()
