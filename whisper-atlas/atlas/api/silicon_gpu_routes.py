"""Live multi-vendor adapter discovery for the unified ATLAS HTTP server."""
from __future__ import annotations

from dataclasses import asdict
import logging
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LOGGER = logging.getLogger(__name__)
GPU_PATH = "/v1/system/gpus"
BACKEND_PATH = "/v1/silicon/backends"


def _adapter_infos():
    import wgpu
    from atlas.silicon.wgpu_driver import WgpuComputeDriver

    try:
        return WgpuComputeDriver.list_adapters()
    except wgpu.GPUError as exc:
        raise RuntimeError(f"native GPU enumeration failed: {exc}") from exc


def gpu_snapshot() -> dict[str, Any]:
    adapters = _adapter_infos()
    return {"adapters": [asdict(item) for item in adapters], "count": len(adapters),
            "index_namespace": "wgpu enumeration",
            "note": "One physical device can expose multiple backend adapters."}


def backend_snapshot() -> dict[str, Any]:
    import wgpu
    from atlas.silicon.universal_router import WgpuBackend, discover_backends

    discovery = discover_backends(probe_wgpu=False)
    records = []
    errors = list(discovery.errors)
    for backend in discovery.backends:
        actual = backend.vector_add([1.25, -2.0], [2.75, 5.0])
        if actual.tolist() != [4.0, 3.0]:
            raise RuntimeError(f"{backend.info.name} arithmetic verification failed")
        records.append({**asdict(backend.info), "gpu_adapter": None, "compute_verified": True})
    for item in _adapter_infos():
        try:
            backend = WgpuBackend(item.index, prefer_backend=item.backend_type)
            actual = backend.vector_add([1.25, -2.0], [2.75, 5.0])
            if actual.tolist() != [4.0, 3.0]:
                raise RuntimeError("arithmetic verification failed")
        except (wgpu.GPUError, RuntimeError) as exc:
            errors.append(f"wgpu adapter {item.index} ({item.device}, {item.backend_type}): {exc}")
            continue
        records.append({**asdict(backend.info), "gpu_adapter": item.index, "compute_verified": True})
    for error in errors:
        LOGGER.warning("Silicon discovery: %s", error)
    return {"backends": records, "count": len(records), "errors": errors,
            "status": "partial" if errors else "ok",
            "verification": "live float32 vector addition; not model-inference certification"}


def handle_silicon_gpu_route(path: str) -> tuple[int, dict[str, Any]] | None:
    if path not in (GPU_PATH, BACKEND_PATH):
        return None
    try:
        return 200, gpu_snapshot() if path == GPU_PATH else backend_snapshot()
    except (ImportError, RuntimeError) as exc:
        LOGGER.exception("Silicon discovery failed for %s", path)
        return 503, {"error": {"code": "silicon_discovery_failed", "message": str(exc)}}


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_194_gpu_routes.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_194_GPU_ROUTES_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
