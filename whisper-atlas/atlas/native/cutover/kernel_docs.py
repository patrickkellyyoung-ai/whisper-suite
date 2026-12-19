"""ATLAS3-195-R2: Developer kernel authoring guide generator & validator (docs/NATIVE_KERNELS.md)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KernelSpec:
    name: str
    backend: str
    dtype: str
    tile_m: int
    tile_n: int
    alignment_bytes: int = 16


REQUIRED_SECTIONS = (
    "# Whisper ATLAS Native Kernel Authoring Guide",
    "## 1. Zero-Wrapper ABI & Tensor Layout",
    "## 2. Backend Dispatch (CUDA -> Vulkan -> CPU)",
    "## 3. Numerical Parity & Tolerance Gates",
)


def render_kernel_guide(specs: list[KernelSpec]) -> str:
    lines = [
        "# Whisper ATLAS Native Kernel Authoring Guide",
        "",
        "Zero-Wrapper native inference kernels (no llama.cpp / llama-server subprocesses).",
        "",
        "## 1. Zero-Wrapper ABI & Tensor Layout",
        "- All device buffers must be 16-byte aligned (`uintptr_t % 16 == 0`).",
        "- Row-major contiguous `[batch, seq_len, hidden_dim]` layout.",
        "",
        "## 2. Backend Dispatch (CUDA -> Vulkan -> CPU)",
        "| Kernel | Backend | Dtype | Tile (M x N) | Alignment |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in specs:
        lines.append(
            f"| `{s.name}` | {s.backend} | {s.dtype} | {s.tile_m}x{s.tile_n} | {s.alignment_bytes}B |"
        )
    lines.extend(
        [
            "",
            "## 3. Numerical Parity & Tolerance Gates",
            "- FP16/BF16 vs FP32 reference: `max_abs_err <= 1e-2`, `cosine_sim >= 0.999`.",
            "- Quantized Q4_K/Q8_0: `max_abs_err <= 5e-2`.",
        ]
    )
    return "\n".join(lines) + "\n"


def validate_guide(markdown: str) -> bool:
    return all(sec in markdown for sec in REQUIRED_SECTIONS)


def write_guide(out_path: Path, specs: list[KernelSpec]) -> Path:
    content = render_kernel_guide(specs)
    if not validate_guide(content):
        raise ValueError("Generated kernel guide is missing required sections")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> None:
    specs = [
        KernelSpec("gemm_q4k", "CUDA", "fp16", 64, 64),
        KernelSpec("rmsnorm_f32", "Vulkan", "fp32", 1, 256),
        KernelSpec("rope_neox", "CPU", "fp32", 1, 128),
    ]
    md = render_kernel_guide(specs)
    assert validate_guide(md) is True
    assert "`gemm_q4k`" in md and "64x64" in md
    doc_path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\docs\NATIVE_KERNELS.md")
    write_guide(doc_path, specs)
    assert doc_path.is_file() and doc_path.stat().st_size > 400
    print("ATLAS3-195-R2 PASS: kernel_docs verified")


if __name__ == "__main__":
    main()
