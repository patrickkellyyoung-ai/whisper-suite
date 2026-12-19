"""Strict CLI backend selection and live Silicon compute diagnostics."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Sequence

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if TYPE_CHECKING:
    from atlas.silicon.universal_router import SiliconBackend

BACKENDS = ("auto", "cuda", "wgpu", "vulkan", "dx12", "metal", "hip", "cpu")


def adapter_index(value: str) -> int:
    try:
        index = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU adapter must be a nonnegative integer") from exc
    if index < 0:
        raise argparse.ArgumentTypeError("GPU adapter must be a nonnegative integer")
    return index


def add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="compute provider; explicit requests never silently fall back")
    parser.add_argument("--gpu-adapter", type=adapter_index,
                        help="wgpu enumeration index, or CUDA/HIP device ordinal; auto with an index uses wgpu")


def select_backend(backend: str = "auto", gpu_adapter: int | None = None) -> SiliconBackend:
    """Resolve flags to an initialized provider, preserving explicit API constraints."""
    from atlas.silicon.universal_router import (
        BackendRouter, BackendUnavailable, CpuBackend, TorchBackend, WgpuBackend,
    )

    if backend not in BACKENDS:
        raise ValueError(f"unknown backend: {backend}")
    if gpu_adapter is not None and (
        isinstance(gpu_adapter, bool) or not isinstance(gpu_adapter, int) or gpu_adapter < 0
    ):
        raise ValueError("GPU adapter must be a nonnegative integer")
    if backend == "cpu":
        if gpu_adapter is not None:
            raise ValueError("--gpu-adapter cannot be used with the CPU backend")
        return CpuBackend()
    if backend == "auto" and gpu_adapter is None:
        return BackendRouter().selected
    if backend in ("cuda", "hip"):
        import torch

        actual = "hip" if getattr(torch.version, "hip", None) else "cuda"
        index = 0 if gpu_adapter is None else gpu_adapter
        if actual != backend or not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise BackendUnavailable(f"requested {backend} device {index} unavailable")
        return TorchBackend(backend, f"cuda:{index}")

    from atlas.silicon.wgpu.adapters import AdapterUnavailable, select_adapter

    try:
        chosen = select_adapter(backend, index=gpu_adapter)
    except AdapterUnavailable as exc:
        raise BackendUnavailable(str(exc)) from exc
    return WgpuBackend(chosen.index, prefer_backend=chosen.backend_type)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas silicon", description=__doc__)
    add_backend_arguments(parser)
    parser.add_argument("--self-test", action="store_true", help="run live hardware acceptance tests")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "doctor":
        from atlas.silicon.cli_doctor import main as doctor_main
        return doctor_main(raw[1:])
    if raw and raw[0] == "bench":
        from atlas.silicon.cli_bench import main as bench_main
        return bench_main(raw[1:])
    ns = build_parser().parse_args(raw)
    if ns.self_test:
        import pytest

        tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_193_cli_backends.py"
        result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
        if result == pytest.ExitCode.OK:
            print("SILICON_193_CLI_BACKENDS_PASS")
        return int(result)
    try:
        selected = select_backend(ns.backend, ns.gpu_adapter)
        result = selected.vector_add([1.25, -2.0, 8.5], [2.75, 5.0, -0.5])
        if result.tolist() != [4.0, 3.0, 8.0]:
            raise RuntimeError(f"backend arithmetic verification failed: {result}")
    except (ValueError, RuntimeError, ImportError) as exc:
        print(f"atlas silicon: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"requested": ns.backend, "gpu_adapter": ns.gpu_adapter,
                      "selected": asdict(selected.info), "vector_add": result.tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
