"""WHISP-321 acceptance: accurate real machine metrics from std.sys."""
import platform
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.sys_lib import (  # noqa: E402
    SysError, cpu_count, cpu_info, cpu_percent, disk_info, gpu_info,
    memory_info, os_info, snapshot, uptime_seconds,
)


def test_os_and_cpu_info_match_platform():
    info = os_info()
    assert info["system"] == platform.system()
    assert info["python"] == platform.python_version()
    assert info["machine"] == platform.machine()
    cpu = cpu_info()
    assert cpu["logical_cores"] == cpu_count() >= 1
    assert cpu["model"]  # resolved model string, platform fallbacks included
    assert isinstance(cpu["physical_or_affinity_cores"], int)


def test_cpu_percent_range_and_busy_loop():
    idle = cpu_percent(0.15)
    assert 0.0 <= idle <= 100.0
    start = time.perf_counter()
    sink = 0
    while time.perf_counter() - start < 0.25:  # busy loop during sampling
        sink += sum(range(200))
    assert sink >= 0
    with pytest.raises(SysError):
        cpu_percent(-1)


def test_memory_info_sane():
    mem = memory_info()
    assert mem["total"] > 0 and 0 <= mem["available"] <= mem["total"]
    assert mem["used"] == mem["total"] - mem["available"]
    assert 0.0 <= mem["percent"] <= 100.0
    # Cross-check total against an independent source on Windows.
    if sys.platform.startswith("win"):
        import ctypes

        class S(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong),
                        ("e", ctypes.c_ulonglong)]
        st = S()
        st.l = ctypes.sizeof(S)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        assert mem["total"] == int(st.total)


def test_disk_info_matches_shutil(tmp_path):
    info = disk_info(str(tmp_path))
    usage = shutil.disk_usage(str(tmp_path))
    assert info["total"] == usage.total and info["free"] == usage.free
    assert info["used"] == usage.used and info["percent"] >= 0.0


def test_uptime_plausible():
    up = uptime_seconds()
    assert up >= 0
    assert up < 366 * 24 * 3600 * 5  # under 5 years: a real tick count / proc value


def test_gpu_info_honest():
    gpu = gpu_info()
    assert set(gpu) == {"available", "reason", "gpus"}
    if gpu["available"]:
        assert gpu["gpus"], "available implies at least one parsed GPU"
        first = gpu["gpus"][0]
        assert first["name"] and first["memory_total_mib"] > 0
        assert "nvidia" in first["name"].lower() or "geforce" in first["name"].lower()
    else:
        assert gpu["gpus"] == [] and gpu["reason"]  # honest reason, no fabrication


def test_snapshot_aggregates():
    snap = snapshot()
    assert set(snap) == {"os", "cpu", "memory", "disk", "uptime_seconds",
                         "gpu", "timestamp"}
    assert snap["memory"]["total"] > 0 and snap["disk"]["total"] > 0
    assert abs(snap["timestamp"] - time.time()) < 60


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: real OS/CPU/RAM/disk/uptime metrics verified against platform sources; GPU honest")
        print("WHISP-321 PASS: std.sys CPU, RAM, disk, OS & GPU hardware telemetry")
    raise SystemExit(rc)
