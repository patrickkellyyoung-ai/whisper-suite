"""Execute isolated golden-inference checks; never infer support from test exit codes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.matrix import CompatMatrix
from atlas.qa.numerical import compare_logits, load_npy

BACKENDS = ("cpu-native", "torch-cuda", "native-cuda")
FORMATS = ("gguf", "safetensors", "safetensors_sharded")
ARCHITECTURES = ("llama", "qwen2")
DTYPES = ("F32", "F16", "BF16", "Q8_0", "Q4_0", "F32+I8")
ATOL = RTOL = 1e-4


@dataclass(frozen=True)
class Fixture:
    format: str
    arch: str
    dtype: str
    relative_path: str

    @property
    def path(self) -> Path:
        return ROOT / "fixtures" / f"golden_{self.arch}_tiny" / self.relative_path


FIXTURES = tuple(
    Fixture(fmt, arch, dtype, path)
    for arch in ARCHITECTURES
    for fmt, dtype, path in (
        ("gguf", "F32", "model_f32.gguf"),
        ("safetensors", "F32", r"single_safetensors\model.safetensors"),
        ("safetensors_sharded", "F32",
         r"sharded_safetensors\model.safetensors.index.json"),
        # This fixture is NOT packed GGML Q8_0. Do not verify Q8_0 with I8 weights.
        ("gguf", "F32+I8", "model_q8_0.gguf"),
    )
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_output(output, golden) -> dict:
    """Compare actual logits, accepting either final-position or all-position ABI."""
    if hasattr(output, "detach"):
        output = output.detach().cpu().tolist()
    elif hasattr(output, "tolist"):
        output = output.tolist()
    if not isinstance(output, list) or not output:
        raise ValueError("backend returned no logits")
    if isinstance(output[0], (float, int)):
        reference = golden[0][-1]
        scope = "last-position logits"
    else:
        if len(output) == 1 and isinstance(output[0][0], list):
            output = output[0]
        reference = golden[0]
        scope = "all-position logits"
    result = compare_logits(output, reference, atol=ATOL, rtol=RTOL, top5_min=1.0)
    metrics = result.to_dict()
    metrics["scope"] = scope
    metrics["passed"] = result.passed and result.top1_agreement == 1.0
    return metrics


def backend_instance(name: str):
    if name == "cpu-native":
        from atlas.backends.cpu_native import CpuNativeBackend
        return CpuNativeBackend()
    if name == "native-cuda":
        from atlas.backends.native_cuda import NativeCudaBackend
        return NativeCudaBackend()
    if name == "torch-cuda":
        from atlas.backends.torch_cuda_backend import TorchCudaBackend
        return TorchCudaBackend(policy="error")
    raise ValueError(f"unknown backend: {name}")


def verify_cell(index: int, backend_name: str) -> dict:
    from atlas.sources.factory import open_tensor_source

    fixture = FIXTURES[index]
    reference_file = fixture.path.parents[
        0 if fixture.format == "gguf" else 1
    ] / "reference_outputs.json"
    golden_file = reference_file.with_name("expected_logits_f32.npy")
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    golden = load_npy(golden_file)
    source = open_tensor_source(fixture.path)
    handle = None
    try:
        tensors = source.list_tensors()
        actual_dtypes = "+".join(sorted({t.dtype.upper() for t in tensors}))
        if actual_dtypes != fixture.dtype:
            raise ValueError(f"fixture dtype {actual_dtypes} != requested {fixture.dtype}")
        metadata = source.metadata()
        config = metadata.get("config", {})
        actual_arch = (metadata.get("general.architecture") or
                       metadata.get("model_type") or config.get("model_type"))
        if actual_arch != fixture.arch:
            raise ValueError(f"fixture architecture {actual_arch!r} != {fixture.arch}")
        inputs = {fixture.path, reference_file, golden_file}
        inputs.update(Path(t.shard_path) for t in tensors if t.shard_path)
        config_path = fixture.path.parent / "config.json"
        if config_path.is_file():
            inputs.add(config_path)
        hashes = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(inputs)}
        backend = backend_instance(backend_name)
        if not backend.is_available():
            return {"status": "UNAVAILABLE", "verified": False,
                    "note": json.dumps(backend.device_info(), sort_keys=True),
                    "input_sha256": hashes}
        handle = backend.load_model(
            source, {"device": "cpu" if backend_name == "cpu-native" else "cuda:0"}
        )
        output = backend.forward(handle, reference["prompt_ids"])
        if getattr(handle, "fallback_used", False):
            raise ValueError("CPU fallback cannot verify a CUDA cell")
        if backend_name == "torch-cuda" and output.device.type != "cuda":
            raise ValueError("torch-cuda returned non-CUDA output")
        metrics = compare_output(output, golden)
        for path, digest in hashes.items():
            if sha256(ROOT / path) != digest:
                raise ValueError(f"input changed during verification: {path}")
        passed = metrics["passed"]
        runtime_files = {
            Path(module.__file__).resolve()
            for name, module in tuple(sys.modules.items())
            if name.startswith("atlas.") and getattr(module, "__file__", None)
            and Path(module.__file__).is_file()
        }
        device_info = backend.device_info()
        library = device_info.get("library_path")
        if library:
            runtime_files.add(Path(library))
        return {
            "status": "VERIFIED" if passed else "FAILED",
            "verified": passed,
            "note": metrics["scope"] + ": " + (
                "golden numerical parity" if passed else
                "; ".join(metrics["reasons"]) or "top-1 mismatch"
            ),
            "metrics": metrics,
            "input_sha256": hashes,
            "runtime_sha256": {str(path): sha256(path) for path in sorted(runtime_files)},
            "device_info": device_info,
        }
    finally:
        try:
            if handle is not None:
                backend.unload_model(handle)
        finally:
            source.close()


def run_cell(index: int, backend: str, timeout: float) -> dict:
    command = [sys.executable, str(Path(__file__).resolve()),
               "--worker", str(index), "--backend", backend]
    try:
        process = subprocess.run(command, cwd=ROOT, capture_output=True,
                                 text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "ERROR", "verified": False,
                "note": f"worker timed out after {timeout:g}s", "command": command}
    evidence = {"command": command, "returncode": process.returncode,
                "stdout": process.stdout, "stderr": process.stderr}
    if process.returncode:
        return {**evidence, "status": "ERROR", "verified": False,
                "note": process.stderr.strip()[-1800:] or
                        f"worker exited {process.returncode}"}
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        return {**evidence, "status": "ERROR", "verified": False,
                "note": f"invalid worker evidence: {exc}"}
    # A successful worker process alone proves nothing about inference.
    verified = (
        result.get("status") == "VERIFIED" and
        result.get("verified") is True and
        result.get("metrics", {}).get("passed") is True and
        bool(result.get("input_sha256")) and bool(result.get("runtime_sha256"))
    )
    if result.get("status") == "VERIFIED" and not verified:
        result = {**result, "status": "ERROR",
                  "note": "worker claimed verification without complete passing evidence"}
    return {**result, **evidence, "verified": verified}


def build_matrix(timeout: float = 60) -> dict:
    matrix = CompatMatrix()
    rows = []
    fixtures = {(f.format, f.arch, f.dtype): i for i, f in enumerate(FIXTURES)}
    for fmt, arch, dtype, backend in product(FORMATS, ARCHITECTURES, DTYPES, BACKENDS):
        index = fixtures.get((fmt, arch, dtype))
        if index is None or not FIXTURES[index].path.is_file():
            result = {"status": "UNTESTED", "verified": False,
                      "note": "No golden fixture; no support claim."}
        else:
            result = run_cell(index, backend, timeout)
        cell = matrix.record(format=fmt, arch=arch, dtype=dtype, backend=backend,
                             verified=result["verified"], note=result["note"])
        rows.append({**cell, **result})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "executable": sys.executable,
        "generator_sha256": sha256(Path(__file__).resolve()),
        "tolerances": {"atol": ATOL, "rtol": RTOL, "top5_min": 1.0,
                       "top1_min": 1.0},
        "verified_count": matrix.to_dict()["verified_count"],
        "total": len(rows), "cells": rows,
    }


def render_markdown(report: dict) -> str:
    def escape(value) -> str:
        return " ".join(str(value).split()).replace("|", r"\|")

    lines = [
        "# ATLAS Compatibility Matrix", "",
        f"Generated: {report['generated_at']}", "",
        "**Only VERIFIED cells are supported by this run.** UNAVAILABLE, ERROR,",
        "FAILED and UNTESTED never imply inference support. A passing refusal",
        "test, a parsed header, and precomputed golden logits are not inference.",
        "Cells not listed here are unverified, not implicitly supported.", "",
        f"Verified: {report['verified_count']} / {report['total']}.",
        "Scope: bundled tiny Llama/Qwen2 golden models, three storage layouts,",
        "and the cpu-native, torch-cuda and native-cuda backends on this host.",
        "This is fixture-level evidence, not a claim about all external models.",
        "F32+I8 means the mixed sidecar-scale fixture, NOT packed GGML Q8_0.", "",
        "Each available fixture/backend pair runs in an isolated subprocess.",
        "Float logits must match the independent golden reference at absolute",
        "and relative tolerance 1e-4, with exact top-1 and top-5 agreement.",
        "Native per-token ABIs verify the final position only; Torch verifies",
        "all prompt positions. No CPU fallback can verify a CUDA cell.", "",
        "Reproduce with the recorded Python executable:",
        r"`python scripts\build_compat_matrix.py`.",
        "See COMPATIBILITY.json for commands, exit codes, stdout/stderr,",
        "numerical metrics, device info, and input/runtime SHA-256 hashes.", "",
        "| Format | Architecture | Dtype | Backend | Result | Evidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cell in report["cells"]:
        values = [cell[key] for key in ("format", "arch", "dtype", "backend", "status", "note")]
        lines.append("| " + " | ".join(escape(value) for value in values) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "COMPATIBILITY.md")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--worker", type=int, choices=range(len(FIXTURES)),
                        help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if args.worker is not None:
        if args.backend is None:
            parser.error("--worker requires --backend")
        print(json.dumps(verify_cell(args.worker, args.backend), allow_nan=False))
        return 0
    report = build_matrix(args.timeout)
    args.output.write_text(render_markdown(report), encoding="utf-8")
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    counts = {status: sum(c["status"] == status for c in report["cells"])
              for status in ("VERIFIED", "FAILED", "UNAVAILABLE", "ERROR", "UNTESTED")}
    print(json.dumps(counts, sort_keys=True))
    print(f"Wrote {args.output} and {args.output.with_suffix('.json')}")
    print("ATLAS_290_OK: report generated; only VERIFIED cells claim support")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
