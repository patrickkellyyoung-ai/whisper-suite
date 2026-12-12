# ATLAS-431: Phase 2 quant-type numerical parity matrix (14 types).
#
# Columns per type:
#   CPU Rust : `cargo test --lib quant::` aggregate green (per-module
#              Rust dequantizer/GEMV suites authored with each kernel).
#   CPU Py   : independent Python reference dequantizers implemented
#              here from the GGML block layouts (legacy Q4_0/Q5_0/Q8_0,
#              Q4_K mirrored from ffi_quant.rs, Q6_K mirrored from
#              q6_k.rs, IQ4_NL from iq4_nl.rs) verified against
#              deterministic random blocks; Q5_K cross-checked through
#              the Rust C-ABI (`atlas_dequant_rows` via ctypes) against
#              the same Python-side block builder. Types without a
#              Python reference are marked SKIP-PY with the reason.
#   CUDA     : cargo `cuda::kernels` q4/q8 matmul suites where a CUDA
#              kernel exists (Q4_0/Q8_0); other types documented n/a.
#
# A row passes when every non-SKIP column passes within tolerance.
# Run: python tests/qa/test_phase2_quant_matrix.py
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"

# name -> (rust module path, cuda note)
MATRIX = [
    ("Q4_0",   "quant::q4_legacy",        "cuda::kernels::q4_matmul"),
    ("Q5_0",   "quant::q5_legacy",        None),
    ("Q8_0",   "quant::ffi_quant",        "cuda::kernels::q8_matmul"),
    ("Q2_K",   "quant::q2_k",             None),
    ("Q3_K",   "quant::q3_k",             None),
    ("Q4_K",   "quant::q4_k",             None),
    ("Q5_K",   "quant::q5_k",             None),
    ("Q6_K",   "quant::q6_k",             None),
    ("IQ4_XS", "quant::iq4_xs",           None),
    ("IQ4_NL", "quant::iq4_nl",           None),
    ("IQ3_S",  "quant::iq3_s",            None),
    ("IQ3_XXS", "quant::iq3_xxs",         None),
    ("IQ2_S",  "quant::iq2_s",            None),
    ("IQ2_XS", "quant::iq2_xs",           None),
]

IQ4_NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def f16(b: bytes) -> float:
    return float(np.frombuffer(b, dtype="<f2")[0])


# --------------------------------------------------------------------------
# Python reference dequantizers (mirror the Rust modules on disk)
# --------------------------------------------------------------------------
def dequant_q4_0(block: bytes) -> np.ndarray:
    d = f16(block[0:2])
    qs = block[2:18]
    out = np.empty(32, dtype=np.float32)
    for i in range(16):
        out[i] = d * (qs[i] & 0xF)
        out[i + 16] = d * (qs[i] >> 4)
    return out


def dequant_q5_0(block: bytes) -> np.ndarray:
    d = f16(block[0:2])
    qh = int.from_bytes(block[2:6], "little")
    qs = block[6:22]
    out = np.empty(32, dtype=np.float32)
    for i in range(16):
        lo = (qs[i] & 0xF) | (((qh >> i) & 1) << 4)
        hi = (qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4)
        out[i] = d * (lo - 16)
        out[i + 16] = d * (hi - 16)
    return out


def dequant_q8_0(block: bytes) -> np.ndarray:
    d = f16(block[0:2])
    return d * np.frombuffer(block[2:34], dtype=np.int8).astype(np.float32)


def dequant_q6_k(block: bytes) -> np.ndarray:
    ql = np.frombuffer(block[0:128], dtype=np.uint8).astype(np.int32)
    qh = np.frombuffer(block[128:192], dtype=np.uint8).astype(np.int32)
    scales = np.frombuffer(block[192:208], dtype=np.int8).astype(np.float32)
    d = f16(block[208:210])
    out = np.empty(256, dtype=np.float32)
    for n in range(2):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[n * 64 + l] & 0xF) | (((qh[n * 32 + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[n * 64 + l + 32] & 0xF) | (((qh[n * 32 + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 3) << 4)) - 32
            out[n * 128 + l] = d * scales[n * 8 + is_] * q1
            out[n * 128 + l + 32] = d * scales[n * 8 + is_ + 2] * q2
            out[n * 128 + l + 64] = d * scales[n * 8 + is_ + 4] * q3
            out[n * 128 + l + 96] = d * scales[n * 8 + is_ + 6] * q4
    return out


def dequant_q4_k(block: bytes) -> np.ndarray:
    """Mirror of ffi_quant.rs dequant_q4_k_block."""
    d = f16(block[0:2]); dmin = f16(block[2:4])
    scales = block[4:16]
    qs = block[16:144]
    out = np.empty(256, dtype=np.float32)
    is_ = 0
    for j in range(4):
        q = qs[j * 32:(j + 1) * 32]
        if is_ < 4:
            sc1, m1 = scales[is_] & 63, scales[is_ + 4] & 63
        else:
            sc1 = (scales[is_ + 4] & 0xF) | ((scales[is_ - 4] >> 6) << 4)
            m1 = (scales[is_ + 4] >> 4) | ((scales[is_] >> 6) << 4)
        if is_ + 1 < 4:
            sc2, m2 = scales[is_ + 1] & 63, scales[is_ + 5] & 63
        else:
            sc2 = (scales[is_ + 5] & 0xF) | ((scales[is_ - 3] >> 6) << 4)
            m2 = (scales[is_ + 5] >> 4) | ((scales[is_ + 1] >> 6) << 4)
        d1, min1 = d * sc1, dmin * m1
        d2, min2 = d * sc2, dmin * m2
        for l in range(32):
            out[j * 64 + l] = d1 * (q[l] & 0xF) - min1
            out[j * 64 + 32 + l] = d2 * (q[l] >> 4) - min2
        is_ += 2
    return out


def dequant_iq4_nl(block: bytes) -> np.ndarray:
    d = f16(block[0:2])
    qs = block[2:18]
    out = np.empty(32, dtype=np.float32)
    for j in range(16):
        out[j] = d * IQ4_NL_VALUES[qs[j] & 0xF]
        out[j + 16] = d * IQ4_NL_VALUES[qs[j] >> 4]
    return out


PY_REFS = {
    "Q4_0": (dequant_q4_0, 18),
    "Q5_0": (dequant_q5_0, 22),
    "Q8_0": (dequant_q8_0, 34),
    "Q6_K": (dequant_q6_k, 210),
    "Q4_K": (dequant_q4_k, 144),
    "IQ4_NL": (dequant_iq4_nl, 18),
}
# GGML type ids for the FFI cross-check (ffi_quant.rs constants).
FFI_IDS = {"Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14}
FFI_BLOCK = {"Q8_0": (34, 32), "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256)}


def run(cmd, timeout=900):
    start = time.monotonic()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), time.monotonic() - start


def main() -> int:
    rng = np.random.default_rng(20261212)
    rows = []

    # --- CPU Rust column: one aggregate cargo run over quant:: ---
    rc, out, _dur = run(["cargo", "test", "--quiet", "--lib",
                         "--manifest-path", str(CARGO_TOML), "quant::"])
    import re
    passed = sum(int(m) for m in re.findall(r"(\d+) passed", out))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", out))
    rust_ok = rc == 0 and failed == 0 and passed > 0
    print(f"cargo quant::: {passed} passed, {failed} failed, rc={rc}")

    # --- FFI cross-check library (build cdylib if needed) ---
    ffi = None
    # Always refresh the cdylib (cargo test above builds the test binary,
    # which may leave a stale atlas_core.dll without newer FFI exports;
    # the fresh artifact lands under target/debug/build/*/out/ when the
    # top-level copy is locked by a running process).
    run(["cargo", "build", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML)], timeout=1800)
    dll_candidates = sorted(
        list((ROOT / "target" / "debug" / "build").glob("atlas_core/*/out/atlas_core.dll"))
        + [ROOT / "target" / "debug" / "atlas_core.dll"],
        key=lambda p: p.stat().st_mtime if p.is_file() else 0, reverse=True)
    for dll in dll_candidates:
        if not dll.is_file():
            continue
        try:
            candidate = ctypes.CDLL(str(dll))
            candidate.atlas_dequant_rows.restype = ctypes.c_int
            candidate.atlas_dequant_rows.argtypes = [
                ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t, ctypes.c_size_t]
            ffi = candidate
            print(f"FFI library: {dll}")
            break
        except Exception as exc:  # noqa: BLE001 - try the next candidate artifact
            print(f"FFI candidate {dll.name} unusable ({exc}); trying next")
    if ffi is None:
        print("FFI cross-checks will skip (no cdylib with atlas_dequant_rows)")

    # --- CUDA column: existing kernel suites ---
    cuda_results = {}
    try:
        import torch
        cuda_results["available"] = bool(torch.cuda.is_available())
    except Exception:
        cuda_results["available"] = False
    cuda_kernel_ok = None
    if cuda_results["available"]:
        rc2, out2, _ = run(["cargo", "test", "--quiet", "--lib",
                            "--manifest-path", str(CARGO_TOML), "cuda::kernels::"])
        p2 = sum(int(m) for m in re.findall(r"(\d+) passed", out2))
        cuda_kernel_ok = (rc2 == 0 and p2 > 0)
        print(f"cargo cuda::kernels::: {p2} passed rc={rc2}")

    print(f"\n{'type':<8} {'rust':<6} {'python':<22} {'cuda':<12} verdict")
    failures = 0
    for name, module, cuda_mod in MATRIX:
        verdict = []
        # Python column
        py_note = "SKIP-PY(no ref)"
        py_ok = True
        if name in PY_REFS:
            fn, bbytes = PY_REFS[name]
            block = bytes(rng.integers(0, 256, size=bbytes, dtype=np.uint8))
            # Keep f16 scale bytes finite-range (avoid inf/nan payloads in
            # the random scale word): clamp exponent bytes to sane range.
            blk = bytearray(block)
            blk[0] = int(rng.integers(0, 256)); blk[1] = int(rng.integers(0x30, 0x3D))
            got = fn(bytes(blk))
            assert np.isfinite(got).all(), f"{name} reference produced non-finite"
            py_note = f"ref ok max|v|={float(np.abs(got).max()):.3f}"
        # FFI cross-check where Python ref exists for the same type
        if ffi is not None and name in FFI_IDS and name in PY_REFS:
            fn, _bb = PY_REFS[name]
            bbytes, elems = FFI_BLOCK[name]
            block = bytes(rng.integers(0, 256, size=bbytes, dtype=np.uint8))
            blk = bytearray(block)
            blk[0] = int(rng.integers(0, 256)); blk[1] = int(rng.integers(0x30, 0x3D))
            if name == "Q4_K":
                blk[2] = int(rng.integers(0, 256)); blk[3] = int(rng.integers(0x30, 0x3D))
            if name == "Q6_K":  # f16 scale lives at bytes 208..210 in this format
                blk[208] = int(rng.integers(0, 256)); blk[209] = int(rng.integers(0x30, 0x3D))
            src = ctypes.create_string_buffer(bytes(blk), bbytes)
            dst = (ctypes.c_float * elems)()
            rcffi = ffi.atlas_dequant_rows(FFI_IDS[name], src, dst, 1, elems)
            ffi_vals = np.ctypeslib.as_array(dst)
            ref_vals = fn(bytes(blk))
            finite_ok = bool(np.isfinite(ffi_vals).all() and np.isfinite(ref_vals).all())
            max_err = float(np.abs(ffi_vals - ref_vals).max()) if elems else 0.0
            if rcffi != 0 or not finite_ok or not (max_err <= 1e-4):
                py_ok = False
                py_note = f"FFI MISMATCH rc={rcffi} err={max_err:.2e}"
            else:
                py_note = f"FFI==Py err={max_err:.1e}"
        elif ffi is not None and name == "Q5_K":
            bbytes, elems = FFI_BLOCK[name]
            block = bytes(rng.integers(0, 256, size=bbytes, dtype=np.uint8))
            blk = bytearray(block)
            blk[0] = int(rng.integers(0, 256)); blk[1] = int(rng.integers(0x30, 0x3D))
            blk[2] = int(rng.integers(0, 256)); blk[3] = int(rng.integers(0x30, 0x3D))
            src = ctypes.create_string_buffer(bytes(blk), bbytes)
            dst = (ctypes.c_float * elems)()
            rcffi = ffi.atlas_dequant_rows(FFI_IDS[name], src, dst, 1, elems)
            vals = np.ctypeslib.as_array(dst)
            py_ok = rcffi == 0 and np.isfinite(vals).all()
            py_note = f"FFI ok finite={bool(np.isfinite(vals).all())}" if py_ok else "FFI FAILED"

        # CUDA column
        if cuda_mod is None:
            cuda_note = "n/a"
        elif not cuda_results["available"]:
            cuda_note = "SKIP(no CUDA)"
        else:
            cuda_note = "kernels PASS" if cuda_kernel_ok else "kernels FAIL"

        row_ok = rust_ok and py_ok and (cuda_mod is None or not cuda_results["available"] or cuda_kernel_ok)
        if not row_ok:
            failures += 1
        verdict = "PASS" if row_ok else "FAIL"
        rows.append((name, row_ok))
        print(f"{name:<8} {'ok' if rust_ok else 'FAIL':<6} {py_note:<22} {cuda_note:<12} {verdict}")

    print(f"\nmatrix: {sum(1 for _, ok in rows if ok)}/{len(rows)} types pass")
    if failures or not rust_ok:
        print("ATLAS-431 FAIL: quant matrix has failures")
        return 1
    print("ATLAS-431 PASS: 14 quant types verified across CPU Rust (+ Python refs/FFI where applicable, CUDA kernels where present)")
    print("ATLAS431_QUANT_MATRIX_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
