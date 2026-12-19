"""Compile a mixed Whisper/WGSL app and send its GPU result to local ATLAS."""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import ShaderBlock, parse_module
from whisper_lang.v2_ai.wgsl_codegen import compile_shader
from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program

if TYPE_CHECKING:
    from wgpu import GPUDevice

_APP = Path(__file__).with_name("gpu_atlas_summary.wh")


def run_app(device: GPUDevice, model: str, measurements: Sequence[int], *, path: Path = _APP) -> str:
    """Run the GPU measurement app from a mixed source file."""
    import wgpu

    if not measurements or any(type(n) is not int or not -(2 ** 31) <= n < 2 ** 31 for n in measurements):
        raise ValueError("Measurements must be a nonempty sequence of i32 values")
    if sum(n for n in measurements if n >= 0) >= 2 ** 31 or sum(n for n in measurements if n < 0) < -(2 ** 31):
        raise ValueError("Measurement sum could overflow i32")
    size = 4 * len(measurements)
    if size > min(device.limits["max-buffer-size"], device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("Measurements exceed the device's storage buffer limit")

    source = path.read_text(encoding="utf-8")
    blocks = [item for item in parse_module(source).items if isinstance(item, ShaderBlock)]
    if len(blocks) != 1:
        raise ValueError("Expected exactly one WGSL shader block")
    (block,) = blocks
    dispatch = compile_shader(device, block, entry_point="summarize")

    def gpu_total() -> int:
        payload = struct.pack(f"<{len(measurements)}i", *measurements)
        values = device.create_buffer_with_data(data=payload, usage=wgpu.BufferUsage.STORAGE)
        output = device.create_buffer(size=4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        dispatch.dispatch((1, 1, 1), bindings={0: [
            {"binding": 0, "resource": {"buffer": values}}, {"binding": 1, "resource": {"buffer": output}},
        ]})
        return struct.unpack("<i", device.queue.read_buffer(output))[0]

    start, end = block.span.start, block.span.end
    # Keep VM line locations aligned with the mixed source.
    host_source = source[:start] + "\n" * source[start:end].count("\n") + source[end:]
    value, _, _ = run_whisper_program(host_source, source_path=path, extra_env={"gpu_total": gpu_total, "model": model})
    if not isinstance(value, str):
        raise RuntimeError("Whisper GPU/ATLAS app did not return a textual response")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("measurement", nargs="*", type=int)
    if argv is None and len(sys.argv) == 1:
        import pytest

        tests = Path(__file__).with_name("test_whisp2_040_pillar1_smoke.py")
        result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
        if result == pytest.ExitCode.OK:
            print("WHISP2-040-R2 GPU ATLAS APP PASSED")
        return int(result)
    args = parser.parse_args(argv)
    if not args.model or not args.measurement:
        parser.error("--model and at least one measurement are required")

    import wgpu

    try:
        device = wgpu.gpu.request_adapter_sync().request_device_sync()
        answer = run_app(device, args.model, args.measurement)
    except (OSError, ValueError, SyntaxError, WhisperRuntimeError) as exc:
        parser.exit(1, f"GPU/ATLAS app failed: {exc}\n")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
