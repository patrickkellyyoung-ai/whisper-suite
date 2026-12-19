"""SILICON-200 release sign-off: live WGSL math across every local backend.

This test executes the RMSNorm compute shader on one adapter for each distinct
device/backend/type combination, including a CPU adapter when available. It
also checks the silicon package for executable llama.cpp dependencies.
"""
from __future__ import annotations

import ast
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests" / "silicon"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402
from test_day0_wgpu_cross_gpu import _run_rmsnorm_on_driver  # noqa: E402

PASS_TOKEN = "SILICON200_UNIVERSAL_SIGNOFF_OK"
_FORBIDDEN_DEPENDENCY = re.compile(
    r"(?:\bimport\s+llama_cpp\b|\bfrom\s+llama_cpp\b|"
    r"(?:llama-server|llama\.cpp|llama_cpp)\s*(?:\.exe)?\s*(?:['\"]|\(|$))",
    re.IGNORECASE,
)


def _distinct_adapters():
    adapters = WgpuComputeDriver.list_adapters()
    selected = {}
    for adapter in adapters:
        key = (adapter.device, adapter.backend_type, adapter.adapter_type)
        selected.setdefault(key, adapter)
    return list(selected.values())


def test_live_rmsnorm_matches_fp64_reference_on_each_backend():
    adapters = _distinct_adapters()
    assert adapters, "no live wgpu adapters detected"
    assert any(adapter.backend_type == "Vulkan" for adapter in adapters), adapters
    observed = set()
    for info in adapters:
        driver = get_wgpu_driver(adapter_index=info.index)
        assert driver.info.device == info.device
        assert driver.info.backend_type == info.backend_type
        error = _run_rmsnorm_on_driver(driver)
        assert math.isfinite(error) and error < 1e-5, (
            f"{info.device} / {info.backend_type} ({info.adapter_type}) max error={error}"
        )
        observed.add((info.device, info.backend_type, info.adapter_type))
        print(f"[SILICON-200 PASS] {info.device} / {info.backend_type} "
              f"({info.adapter_type}) RMSNorm max_diff={error:.2e}")
    assert observed == {(a.device, a.backend_type, a.adapter_type) for a in adapters}
    assert any(kind == "CPU" for _device, _backend, kind in observed), (
        "release sign-off requires a live CPU adapter as well as GPU backends"
    )


def test_driver_cache_and_storage_round_trip_are_live():
    adapters = _distinct_adapters()
    chosen = next((a for a in adapters if a.adapter_type != "CPU"), adapters[0])
    driver = get_wgpu_driver(adapter_index=chosen.index)
    assert get_wgpu_driver(adapter_index=chosen.index) is driver
    values = np.array([1.25, -2.5, 0.0, 9.75], dtype=np.float32)
    buffer = driver.create_storage_buffer(values, read_only=False)
    observed = driver.read_buffer(buffer, np.float32, (4,))
    np.testing.assert_array_equal(observed, values)


def test_silicon_runtime_has_no_llama_executable_dependency():
    silicon = ROOT / "atlas" / "silicon"
    source_files = [p for p in silicon.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".py", ".cu", ".cuh", ".wgsl", ".rs"}
                    and "__pycache__" not in p.parts]
    assert source_files, "atlas.silicon contains no inspectable source files"
    violations = []
    for path in source_files:
        try:
            source = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = source.splitlines()
        if path.suffix.lower() == ".py":
            try:
                module = ast.parse(source)
                if (module.body and isinstance(module.body[0], ast.Expr)
                        and isinstance(module.body[0].value, ast.Constant)
                        and isinstance(module.body[0].value.value, str)):
                    doc = module.body[0]
                    lines[doc.lineno - 1:doc.end_lineno] = [""] * (doc.end_lineno - doc.lineno + 1)
            except SyntaxError as exc:
                raise AssertionError(f"unparseable silicon Python source {path}: {exc}") from exc
        for line_no, line in enumerate(lines, 1):
            if line.lstrip().startswith(("#", "//", "*")):
                continue  # documentation may state the no-llama design constraint
            if _FORBIDDEN_DEPENDENCY.search(line):
                violations.append(f"{path.relative_to(ROOT)}:{line_no}: {line.strip()}")
    assert not violations, "llama.cpp executable/import dependency found:\n" + "\n".join(violations)


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"SILICON-200 PASS: universal live GPU/CPU release sign-off ({len(tests)} gates)")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
