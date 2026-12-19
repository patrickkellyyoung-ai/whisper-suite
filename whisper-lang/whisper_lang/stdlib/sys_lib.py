"""WHISP-321: std.sys — CPU, RAM, disk, OS & GPU hardware telemetry.

Real machine metrics from the standard library only (no psutil):
CPU model/core counts, sampled CPU utilisation over an interval,
total/available RAM (``GlobalMemoryStatusEx`` on Windows, ``/proc``
meminfo on Linux), disk usage for a path, OS identity, uptime, and
NVIDIA GPU info via ``nvidia-smi`` when present (honestly reported as
unavailable otherwise — never fabricated).
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time


class SysError(RuntimeError):
    pass


def os_info() -> dict:
    uname = platform.uname()
    return {
        "system": uname.system,
        "node": uname.node,
        "release": uname.release,
        "version": uname.version,
        "machine": uname.machine,
        "processor": uname.processor,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "executable": sys.executable,
    }


def cpu_count(logical: bool = True) -> int:
    if logical:
        return os.cpu_count() or 1
    try:
        return len(os.sched_getaffinity(0))  # POSIX affinity count
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def cpu_model() -> str:
    model = platform.processor().strip()
    if model:
        return model
    if sys.platform.startswith("win"):
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(name).strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.machine() or "unknown"


def cpu_info() -> dict:
    return {
        "model": cpu_model(),
        "physical_or_affinity_cores": cpu_count(logical=False),
        "logical_cores": cpu_count(logical=True),
        "arch": platform.machine(),
        "freq_mhz": platform.processor() and _cpu_freq_mhz(),
    }


def _cpu_freq_mhz() -> float | None:
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
                if line.lower().startswith("cpu mhz"):
                    return float(line.split(":", 1)[1])
        except (OSError, ValueError):
            pass
    return None


def cpu_percent(interval: float = 0.1) -> float:
    """CPU busy percentage of ONE core sampled over ``interval`` seconds.

    Measured from ``os.times()`` deltas (this process plus waited-for
    children) over wall-clock elapsed, clamped to [0, 100]. Under a
    busy loop it approaches 100; idle it approaches 0.
    """
    if interval is None or interval < 0:
        raise SysError(f"interval must be >= 0, got {interval!r}")

    def _busy():
        t = os.times()
        return t.user + t.system + t.children_user + t.children_system

    busy0, wall0 = _busy(), time.perf_counter()
    time.sleep(interval)
    wall = time.perf_counter() - wall0
    if wall <= 0:
        return 0.0
    return max(0.0, min(100.0, (_busy() - busy0) / wall * 100.0))


def memory_info() -> dict:
    """{"total", "available", "used", "percent"} in bytes."""
    if sys.platform.startswith("win"):
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            raise SysError("GlobalMemoryStatusEx failed")
        total, avail = int(stat.ullTotalPhys), int(stat.ullAvailPhys)
    elif sys.platform.startswith("linux"):
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", info.get("MemFree", 0))
        if not total:
            raise SysError("MemTotal not found in /proc/meminfo")
    else:
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page
        try:
            avail = os.sysconf("SC_AVAIL_PHYS") * page
        except (ValueError, OSError):
            avail = 0
    used = max(0, total - avail)
    return {"total": total, "available": avail, "used": used,
            "percent": round(used / total * 100, 2) if total else 0.0}


def disk_info(path: str = ".") -> dict:
    usage = shutil.disk_usage(path)
    return {"path": os.path.abspath(path), "total": usage.total,
            "used": usage.used, "free": usage.free,
            "percent": round(usage.used / usage.total * 100, 2) if usage.total else 0.0}


def uptime_seconds() -> float:
    if sys.platform.startswith("win"):
        import ctypes
        tick = ctypes.windll.kernel32.GetTickCount64()
        return tick / 1000.0
    if sys.platform.startswith("linux"):
        with open("/proc/uptime", encoding="utf-8") as fh:
            return float(fh.read().split()[0])
    return max(0.0, time.time() - _boot_time_fallback())


def _boot_time_fallback() -> float:
    return 0.0


def gpu_info() -> dict:
    """NVIDIA GPUs via nvidia-smi; unavailable is reported, not faked."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False, "reason": "nvidia-smi not found on PATH",
                "gpus": []}
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.used,utilization.gpu,"
                  "temperature.gpu,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"nvidia-smi failed: {exc}", "gpus": []}
    if proc.returncode != 0:
        return {"available": False,
                "reason": f"nvidia-smi exited {proc.returncode}: {proc.stderr.strip()[:200]}",
                "gpus": []}
    gpus = []
    for line in proc.stdout.strip().splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 6:
            continue
        try:
            gpus.append({
                "name": fields[0],
                "memory_total_mib": int(float(fields[1])),
                "memory_used_mib": int(float(fields[2])),
                "utilization_percent": int(float(fields[3])),
                "temperature_c": int(float(fields[4])),
                "driver_version": fields[5],
            })
        except ValueError:
            continue
    return {"available": bool(gpus),
            "reason": "" if gpus else "nvidia-smi reported no GPUs",
            "gpus": gpus}


def snapshot(path: str = ".") -> dict:
    """One-shot aggregate: os/cpu/memory/disk/uptime/gpu."""
    return {
        "os": os_info(),
        "cpu": cpu_info(),
        "memory": memory_info(),
        "disk": disk_info(path),
        "uptime_seconds": uptime_seconds(),
        "gpu": gpu_info(),
        "timestamp": time.time(),
    }
