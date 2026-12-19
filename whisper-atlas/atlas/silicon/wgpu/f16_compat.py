"""Feature-aware WGSL float templates with explicit FP32 fallback reasons."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from string import Template
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class F16Capabilities:
    adapter_supported: bool
    device_enabled: bool


@dataclass(frozen=True)
class PrecisionShader:
    source: str
    scalar_type: str
    reason: str
    capabilities: F16Capabilities


def capabilities(driver: WgpuComputeDriver) -> F16Capabilities:
    return F16Capabilities("shader-f16" in driver.adapter.features,
                           "shader-f16" in driver.device.features)


def precision_driver(
    backend: str = "auto", *, index: int | None = None, vendor: str | None = None,
    prefer_f16: bool = True,
) -> WgpuComputeDriver:
    driver = open_adapter(backend, index=index, vendor=vendor)
    if prefer_f16 and capabilities(driver).adapter_supported:
        return get_wgpu_driver(adapter_index=driver.info.index,
                               prefer_backend=driver.info.backend_type,
                               required_features=("shader-f16",))
    return driver


def emit_shader(
    float_template: str, driver: WgpuComputeDriver, *, prefer_f16: bool = True,
) -> PrecisionShader:
    """Substitute only $FLOAT / ${FLOAT}; callers must use the matching buffer dtype."""
    template = Template(float_template)
    matches = list(template.pattern.finditer(float_template))
    identifiers = {match.group("named") or match.group("braced") for match in matches
                   if match.group("named") or match.group("braced")}
    if any(match.group("invalid") is not None for match in matches) or identifiers != {"FLOAT"}:
        raise ValueError("shader template must use only the FLOAT placeholder")
    if "enable f16" in float_template:
        raise ValueError("the emitter owns the enable f16 directive")
    support = capabilities(driver)
    if not prefer_f16:
        scalar, reason = "f32", "FP32 explicitly requested"
    elif support.device_enabled:
        scalar, reason = "f16", "shader-f16 enabled on the selected device"
    elif support.adapter_supported:
        scalar, reason = "f32", "adapter supports shader-f16 but device feature is not enabled"
    else:
        scalar, reason = "f32", "selected adapter does not support shader-f16"
    source = template.substitute(FLOAT=scalar)
    if scalar == "f16":
        source = "enable f16;\n" + source
    elif prefer_f16:
        LOGGER.info("WGSL FP32 fallback: %s", reason)
    return PrecisionShader(source, scalar, reason, support)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_157_f16_compat.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_157_F16_COMPAT_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
