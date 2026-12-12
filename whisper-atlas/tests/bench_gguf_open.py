#!/usr/bin/env python3
"""ATLAS-055: GGUF partial-read benchmark & diagnostics.

Measures, for real GGUF files, how long it takes to *open* a model (map it,
parse header + metadata + tensor table, touch no tensor data) and how much
resident memory that costs - and contrasts it with reading the whole file.

Cases
-----
  golden_f32   the repo's golden_llama_tiny/model_f32.gguf fixture (~0.4 MB)
  synthetic    a temporary large GGUF (default 128 MiB: 32k-token vocabulary
               metadata + 4 big F32 tensors) created in the temp dir and
               deleted afterwards. Tensor payload is never read by "partial".

Modes
-----
  partial  mmap + parse header/metadata/tensor table (pure Python reference
           reader implementing the GGUF v2/v3 layout) - measured everywhere.
  full     read the entire file into memory (the thing partial reading avoids).
  rust     the native reader through the ``atlas_gguf_open`` C ABI, measured
           only if atlas_core.dll is present, non-empty and exports the
           symbols; otherwise reported as ``null`` with ``unavailable_reason``.
           Nothing is ever estimated or filled in.

Honesty rules
-------------
  * latency = time.perf_counter_ns around the operation, warm OS cache (the
    cache is not dropped and the report says so); min/median/p95/mean over
    ``--reps`` runs;
  * resident memory = process working set (RSS) measured in a FRESH child
    process before and after one open, so allocator noise from other work
    cannot leak in; reported in MB (1 MB = 1,048,576 bytes), median of
    ``--mem-reps`` children;
  * exit status is non-zero if the report is incomplete or if "partial" on
    the large file touched more than 50% of the file (then it is not partial).

Usage
-----
  python tests/bench_gguf_open.py [--size-mb 128] [--reps 20] [--mem-reps 3]
                                  [--out report.json] [--quick]
Prints the JSON report, then ``ATLAS_055_BENCH_GGUF_OPEN PASS`` on success.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

def find_root() -> Path:
    """Project root: $ATLAS_ROOT, else the nearest ancestor holding the golden fixture,
    else ~/Desktop/Projects/whisper_atlas (lets a copied script still find its data)."""
    env = os.environ.get("ATLAS_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "fixtures" / "golden_llama_tiny" / "model_f32.gguf").is_file():
            return parent
    return Path.home() / "Desktop" / "Projects" / "whisper_atlas"


ROOT = find_root()
GOLDEN = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
MB = 1024 * 1024
PASS_TOKEN = "ATLAS_055_BENCH_GGUF_OPEN PASS"
DEFAULT_ALIGNMENT = 32

_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


# --------------------------------------------------------------------------- reader
class _Cur:
    def __init__(self, buf, version: int):
        self.buf, self.pos, self.version = buf, 0, version
        self.size = len(buf)

    def need(self, n: int) -> None:
        if n < 0 or self.pos + n > self.size:
            raise ValueError(f"truncated at offset {self.pos}: need {n} bytes, have {self.size - self.pos}")

    def unpack(self, fmt: str):
        n = struct.calcsize(fmt)
        self.need(n)
        (v,) = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += n
        return v

    def length(self) -> int:
        return self.unpack("<I" if self.version == 2 else "<Q")

    def string(self) -> str:
        n = self.length()
        self.need(n)
        raw = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return raw.decode("utf-8")


def _value(c: _Cur, type_id: int, depth: int = 0):
    if depth > 8:
        raise ValueError("array nesting too deep")
    if type_id in _FMT:
        return c.unpack(_FMT[type_id])
    if type_id == 8:
        return c.string()
    if type_id == 9:
        inner = c.unpack("<I")
        count = c.length()
        if inner in _FIXED:  # skip fixed-width arrays without materialising them
            c.need(count * _FIXED[inner])
            c.pos += count * _FIXED[inner]
            return f"<array of {count} type-{inner}>"
        if count > c.size:
            raise ValueError(f"array count {count} exceeds file size")
        return [_value(c, inner, depth + 1) for _ in range(count)]
    raise ValueError(f"unknown metadata type {type_id}")


def read_gguf_open(buf) -> dict:
    """Parse header, metadata and tensor table from a buffer. Touches no tensor data."""
    if len(buf) < 8:
        raise ValueError("truncated: shorter than 8 bytes")
    if bytes(buf[0:4]) != b"GGUF":
        raise ValueError(f"bad magic {bytes(buf[0:4])!r}")
    (version,) = struct.unpack_from("<I", buf, 4)
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    c = _Cur(buf, version)
    c.pos = 8
    tensor_count, kv_count = c.length(), c.length()
    if tensor_count > 1_000_000 or kv_count > 1_000_000:
        raise ValueError("tensor/kv count above sanity limit")
    meta = {}
    for _ in range(kv_count):
        key = c.string()
        meta[key] = _value(c, c.unpack("<I"))
    tensors = []
    for _ in range(tensor_count):
        name = c.string()
        n_dims = c.unpack("<I")
        if n_dims > 8:
            raise ValueError(f"tensor {name!r} has {n_dims} dims")
        dims = [c.unpack("<Q") for _ in range(n_dims)]
        ggml_type, offset = c.unpack("<I"), c.unpack("<Q")
        tensors.append({"name": name, "dims": dims, "type": ggml_type, "offset": offset})
    alignment = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"invalid alignment {alignment}")
    data_start = (c.pos + alignment - 1) // alignment * alignment
    return {"version": version, "tensor_count": tensor_count, "kv_count": kv_count,
            "alignment": alignment, "data_start": data_start, "header_bytes": c.pos,
            "tensors": tensors, "metadata": meta}


def open_partial(path: str) -> dict:
    """mmap the file and parse only the container header region."""
    with open(path, "rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            info = read_gguf_open(mm)
    info["metadata"] = {k: v for k, v in info["metadata"].items() if not isinstance(v, list)}
    return info


def open_full(path: str) -> int:
    with open(path, "rb") as fh:
        return len(fh.read())


# --------------------------------------------------------------------------- native
def find_native_dll() -> Path | None:
    for rel in ("target/release/atlas_core.dll", "target/debug/atlas_core.dll",
                "target/release/libatlas_core.so", "target/debug/libatlas_core.so"):
        p = ROOT / rel
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def load_native():
    """Return (lib, None) or (None, reason). Never raises."""
    dll = find_native_dll()
    if dll is None:
        return None, "atlas_core native library not found or empty (build with `cargo build`)"
    try:
        lib = ctypes.CDLL(str(dll))
        lib.atlas_gguf_open.restype = ctypes.c_void_p
        lib.atlas_gguf_open.argtypes = [ctypes.c_char_p]
        lib.atlas_gguf_close.argtypes = [ctypes.c_void_p]
        lib.atlas_gguf_close.restype = None
    except (OSError, AttributeError) as exc:
        return None, f"cannot load {dll.name}: {exc}"
    # Diagnostic probe: a library that cannot open the valid golden fixture is not benchmarked.
    probe = lib.atlas_gguf_open(os.fsencode(str(GOLDEN)))
    if not probe:
        return None, (f"{dll.name} loaded but atlas_gguf_open returned NULL for the valid golden fixture "
                      f"({GOLDEN.name}); native open is broken, so it is not benchmarked")
    lib.atlas_gguf_close(probe)
    return lib, None


def open_native(lib, path: str) -> None:
    h = lib.atlas_gguf_open(os.fsencode(path))
    if not h:
        raise RuntimeError(f"atlas_gguf_open returned NULL for {path}")
    lib.atlas_gguf_close(h)


# --------------------------------------------------------------------------- memory
def resident_bytes() -> int:
    """Current working set / RSS of this process in bytes."""
    try:
        import psutil  # type: ignore
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        pass
    if sys.platform == "win32":
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return int(pmc.WorkingSetSize)
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def peak_resident_bytes() -> int | None:
    """Peak working set where the OS reports it (Windows via psutil), else None."""
    try:
        import psutil  # type: ignore
        return getattr(psutil.Process().memory_info(), "peak_wset", None)
    except ImportError:
        return None


def child_measure(mode: str, path: str) -> dict:
    """Runs inside a fresh interpreter: RSS before/after exactly one open."""
    lib, reason = (load_native() if mode == "rust" else (None, None))
    if mode == "rust" and lib is None:
        return {"available": False, "reason": reason}
    open_partial(str(GOLDEN))  # warm code paths so imports/page-ins are not billed to the case
    before, peak_before = resident_bytes(), peak_resident_bytes()
    t0 = time.perf_counter_ns()
    # Memory is read while the opened file is STILL HELD (mapping alive / buffer alive);
    # reading it after release would report ~0 and be dishonest.
    held = []
    if mode == "partial":
        fh = open(path, "rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        held += [fh, mm]
        info = read_gguf_open(mm)
        kept = info["tensor_count"]
    elif mode == "full":
        with open(path, "rb") as fh:
            data = fh.read()
        held.append(data)
        kept = len(data)
    else:
        handle = lib.atlas_gguf_open(os.fsencode(path))
        if not handle:
            return {"available": False, "reason": "atlas_gguf_open returned NULL"}
        kept = 0
    ms = (time.perf_counter_ns() - t0) / 1e6
    after, peak_after = resident_bytes(), peak_resident_bytes()
    if mode == "partial":
        held[1].close()
        held[0].close()
    elif mode == "rust":
        lib.atlas_gguf_close(handle)
    return {"available": True, "before_bytes": before, "after_bytes": after, "open_ms": ms, "kept": kept,
            "peak_before_bytes": peak_before, "peak_after_bytes": peak_after}


# --------------------------------------------------------------------------- synthetic
def _s(v: str) -> bytes:
    b = v.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def build_synthetic(path: Path, size_mb: int) -> dict:
    """Write a valid large GGUF v3: 32k-token vocab metadata + 4 F32 tensors; payload left zero."""
    n_tokens = 32000
    head = bytearray(b"GGUF")
    head += struct.pack("<I", 3)
    n_tensors = 4
    kvs = [(_s("general.architecture"), 8, _s("llama")),
           (_s("general.alignment"), 4, struct.pack("<I", 32))]
    tokens = b"".join(_s(f"tok_{i:05d}") for i in range(n_tokens))
    kvs.append((_s("tokenizer.ggml.tokens"), 9, struct.pack("<IQ", 8, n_tokens) + tokens))
    head += struct.pack("<QQ", n_tensors, len(kvs))
    for key, t, val in kvs:
        head += key + struct.pack("<I", t) + val
    per_tensor = size_mb * MB // n_tensors // 4096 * 4096  # whole 4096-byte multiples
    cols = 1024
    rows = per_tensor // 4 // cols
    nbytes = rows * cols * 4
    table = bytearray()
    offsets = []
    for i in range(n_tensors):
        off = i * nbytes
        offsets.append(off)
        table += _s(f"blk.{i}.weight") + struct.pack("<I", 2) + struct.pack("<QQ", cols, rows)
        table += struct.pack("<IQ", 0, off)
    head += table
    while len(head) % 32:
        head += b"\0"
    total = len(head) + n_tensors * nbytes
    with open(path, "wb") as fh:
        fh.write(head)
        fh.seek(total - 1)
        fh.write(b"\0")
    return {"path": str(path), "bytes": total, "tensors": n_tensors, "tokens": n_tokens,
            "header_bytes": len(head)}


# --------------------------------------------------------------------------- stats
def summarize(samples_ms: list[float]) -> dict:
    if not samples_ms:
        raise ValueError("no samples")
    s = sorted(samples_ms)
    p95 = s[min(len(s) - 1, max(0, int(round(0.95 * len(s))) - 1))]
    return {"n": len(s), "min_ms": round(s[0], 4), "median_ms": round(statistics.median(s), 4),
            "p95_ms": round(p95, 4), "mean_ms": round(statistics.fmean(s), 4), "max_ms": round(s[-1], 4)}


def time_op(fn, reps: int) -> list[float]:
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append((time.perf_counter_ns() - t0) / 1e6)
    return out


def run_child(mode: str, path: str) -> dict:
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", mode, path],
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"child {mode} failed: {proc.stderr[-400:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def memory_block(mode: str, path: str, reps: int) -> dict:
    runs = [run_child(mode, path) for _ in range(reps)]
    if not runs[0]["available"]:
        return {"measured": False, "value": None, "unavailable_reason": runs[0]["reason"]}
    deltas = [(r["after_bytes"] - r["before_bytes"]) / MB for r in runs]
    peaks = [(r["peak_after_bytes"] - r["peak_before_bytes"]) / MB for r in runs
             if r.get("peak_after_bytes") is not None and r.get("peak_before_bytes") is not None]
    return {"measured": True, "runs": reps, "taken_while": "file still open/held",
            "peak_delta_mb": round(statistics.median(peaks), 3) if peaks else None,
            "resident_delta_mb": round(statistics.median(deltas), 3),
            "resident_delta_mb_all": [round(d, 3) for d in deltas],
            "resident_after_mb": round(statistics.median(r["after_bytes"] for r in runs) / MB, 3),
            "single_open_ms": round(statistics.median(r["open_ms"] for r in runs), 4)}


def bench_case(label: str, path: str, reps: int, mem_reps: int, lib, native_reason) -> dict:
    size = os.path.getsize(path)
    info = open_partial(path)
    case = {"label": label, "file_bytes": size, "file_mb": round(size / MB, 3),
            "tensor_count": info["tensor_count"], "kv_count": info["kv_count"],
            "header_bytes": info["header_bytes"], "cache": "warm (OS file cache not dropped)", "modes": {}}
    full_reps = max(3, reps // 4) if size > 32 * MB else reps
    plans = {"partial": (lambda: open_partial(path), reps), "full": (lambda: open_full(path), full_reps)}
    if lib is not None:
        plans["rust"] = (lambda: open_native(lib, path), reps)
    for mode, (fn, n) in plans.items():
        case["modes"][mode] = {"latency": summarize(time_op(fn, n)), "memory": memory_block(mode, path, mem_reps)}
    if lib is None:
        case["modes"]["rust"] = {"latency": None, "memory": None, "unavailable_reason": native_reason}
    return case


def check_report(report: dict) -> list[str]:
    """Return a list of honesty/completeness violations (empty = good)."""
    bad = []
    for case in report["cases"]:
        for mode in ("partial", "full"):
            m = case["modes"].get(mode)
            if not m or not m["latency"] or not m["memory"] or not m["memory"].get("measured"):
                bad.append(f"{case['label']}/{mode}: missing measurement")
                continue
            if m["latency"]["median_ms"] <= 0:
                bad.append(f"{case['label']}/{mode}: non-positive latency")
        rust = case["modes"].get("rust", {})
        if rust.get("latency") is None and not rust.get("unavailable_reason"):
            bad.append(f"{case['label']}/rust: null without a reason")
    big = max(report["cases"], key=lambda c: c["file_bytes"])
    part = (big["modes"].get("partial") or {}).get("memory") or {}
    if part.get("measured") and big["file_mb"] >= 32 and part["resident_delta_mb"] > 0.5 * big["file_mb"]:
        bad.append(f"partial open on {big['label']} touched {part['resident_delta_mb']} MB of {big['file_mb']} MB")
    return bad


def run(args) -> dict:
    lib, native_reason = load_native()
    cases = []
    if not GOLDEN.is_file():
        raise SystemExit(f"golden fixture missing: {GOLDEN}")
    cases.append(bench_case("golden_f32", str(GOLDEN), args.reps, args.mem_reps, lib, native_reason))
    with tempfile.TemporaryDirectory(prefix="atlas055_") as tmp:
        syn = Path(tmp) / "synthetic.gguf"
        meta = build_synthetic(syn, args.size_mb)
        case = bench_case("synthetic", str(syn), args.reps, args.mem_reps, lib, native_reason)
        case["synthetic"] = {k: meta[k] for k in ("bytes", "tensors", "tokens", "header_bytes")}
        cases.append(case)
    return {"schema": "atlas.bench_gguf_open/1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "platform": platform.platform(),
            "native_library": None if lib is None else str(find_native_dll()),
            "units": {"latency": "ms", "memory": "MB (1 MiB = 1048576 bytes)"},
            "reps": args.reps, "mem_reps": args.mem_reps, "cases": cases}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GGUF partial-read benchmark")
    ap.add_argument("--size-mb", type=int, default=128)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--mem-reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="small file, few reps (for tests)")
    ap.add_argument("--child", nargs=2, metavar=("MODE", "PATH"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(child_measure(*args.child)))
        return 0
    if args.quick:
        args.size_mb, args.reps, args.mem_reps = 8, 5, 2
    report = run(args)
    problems = check_report(report)
    report["problems"] = problems
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    if problems:
        print("BENCH_FAIL " + "; ".join(problems), file=sys.stderr)
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
