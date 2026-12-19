"""Statically validate WGSL compute blocks against a WebGPU device and host ABI."""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    from wgpu import GPUComputePipeline, GPUDevice
    from wgpu.structs import BindGroupLayoutEntry


class WGSLValidationError(ValueError):
    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"{stage}: {message}")


_WGSL_TOKEN = re.compile(r"/\*|\*/|//[^\r\n]*|[A-Za-z_]\w*|[0-9][A-Za-z0-9]*|[^\s]")
_INTEGER = re.compile(r"(?:[0-9]+|0[xX][0-9a-fA-F]+)[iu]?")


def _require_static_workgroups(wgsl: str) -> None:
    # Native pipeline validation can miss device-limit violations in overrides.
    tokens = []
    depth = 0
    index = 0
    while match := _WGSL_TOKEN.search(wgsl, index):
        token = match.group()
        index = match.end()
        if token.startswith("//"):
            if depth:
                index = match.start() + 2
        elif token == "/*":
            depth += 1
        elif token == "*/" and depth:
            depth -= 1
        elif not depth:
            tokens.append(token)

    for offset in range(len(tokens) - 2):
        if tokens[offset:offset + 3] != ["@", "workgroup_size", "("]:
            continue
        for token in tokens[offset + 3:]:
            if token == ")":
                break
            if token != "," and not _INTEGER.fullmatch(token):
                raise WGSLValidationError("workgroup size", "use fixed integer literals for all dimensions")


def validate_compute_block(
    device: GPUDevice,
    wgsl: str,
    *,
    entry_point: str = "main",
    bindings: Sequence[Sequence[BindGroupLayoutEntry]] | None = None,
    constants: Mapping[str, float] | None = None,
    label: str = "Whisper WGSL block",
) -> GPUComputePipeline:
    """Validate without dispatching and return the validated compute pipeline.

    Workgroup dimensions must be literal integers so native limit checks apply.
    Explicit binding entries are indexed by group; pass an empty group for
    gaps. Omitting bindings lets WebGPU infer the layout for the entry point.
    """
    from wgpu import GPUValidationError

    try:
        module = device.create_shader_module(label=label, code=wgsl)
    except GPUValidationError as exc:
        raise WGSLValidationError("shader module", str(exc)) from exc

    _require_static_workgroups(wgsl)
    layout = "auto"
    if bindings is not None:
        try:
            groups = []
            for index, entries in enumerate(bindings):
                group = device.create_bind_group_layout(
                    label=f"{label} group {index}", entries=entries,
                )
                groups.append(group)
            layout = device.create_pipeline_layout(label=label, bind_group_layouts=groups)
        except GPUValidationError as exc:
            raise WGSLValidationError("host binding layout", str(exc)) from exc

    stage = {"module": module, "entry_point": entry_point}
    if constants is not None:
        stage["constants"] = dict(constants)
    try:
        return device.create_compute_pipeline(label=label, layout=layout, compute=stage)
    except GPUValidationError as exc:
        raise WGSLValidationError("compute entry point", str(exc)) from exc


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_005_wgsl_validator.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-005-R2 WGSL VALIDATOR PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
