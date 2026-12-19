"""Compile Whisper WGSL AST blocks to reusable WebGPU compute dispatches."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import ShaderBlock, parse_module
from whisper_lang.v2_ai.shader_hotreload import ShaderCompileError
from whisper_lang.v2_ai.wgsl_validator import validate_compute_block

if TYPE_CHECKING:
    from wgpu import GPUComputePipeline, GPUDevice
    from wgpu.structs import BindGroupEntry, BindGroupLayoutEntry


@dataclass(frozen=True)
class ComputeDispatch:
    device: GPUDevice
    pipeline: GPUComputePipeline
    label: str

    def dispatch(
        self, workgroups: tuple[int, int, int], *, bindings: Mapping[int, Sequence[BindGroupEntry]]
    ) -> None:
        """Bind the host resources, encode compute work, and submit to the device queue."""
        limit = self.device.limits["max-compute-workgroups-per-dimension"]
        if len(workgroups) != 3 or any(type(n) is not int or not 1 <= n <= limit for n in workgroups):
            raise ValueError(f"{self.label}: workgroups must be three integers in [1, {limit}]")
        group_limit = self.device.limits["max-bind-groups"]
        if any(type(index) is not int or not 0 <= index < group_limit for index in bindings):
            raise ValueError(f"{self.label}: bind group index must be in [0, {group_limit})")

        groups = [
            (index, self.device.create_bind_group(
                label=f"{self.label} group {index}",
                layout=self.pipeline.get_bind_group_layout(index),
                entries=bindings[index],
            ))
            for index in sorted(bindings)
        ]
        encoder = self.device.create_command_encoder(label=self.label)
        compute = encoder.begin_compute_pass(label=self.label)
        compute.set_pipeline(self.pipeline)
        for index, group in groups:
            compute.set_bind_group(index, group)
        compute.dispatch_workgroups(*workgroups)
        compute.end()
        self.device.queue.submit([encoder.finish()])


def extract_shader(source: str, *, index: int = 0) -> ShaderBlock:
    """Select a module-level shader by source order."""
    blocks = [item for item in parse_module(source).items if isinstance(item, ShaderBlock)]
    if type(index) is not int or not 0 <= index < len(blocks):
        raise ValueError(f"Shader index {index!r} is outside the module's {len(blocks)} WGSL blocks")
    return blocks[index]


def extract_wgsl_for_reload(source: str, *, index: int = 0) -> str:
    """Adapt frontend errors to the hot-reload hook's recoverable error type."""
    try:
        return extract_shader(source, index=index).code
    except (SyntaxError, ValueError) as exc:
        raise ShaderCompileError(str(exc)) from exc


def compile_shader(
    device: GPUDevice,
    block: ShaderBlock,
    *,
    entry_point: str = "main",
    bindings: Sequence[Sequence[BindGroupLayoutEntry]] | None = None,
) -> ComputeDispatch:
    """Lower a parsed WGSL block to a device-specific dispatch object."""
    label = f"Whisper shader at {block.span.line}:{block.span.col}"
    pipeline = validate_compute_block(device, block.code, entry_point=entry_point, bindings=bindings, label=label)
    return ComputeDispatch(device, pipeline, label)


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_006_wgsl_codegen.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-006-R2 WGSL DISPATCH PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
