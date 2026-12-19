"""Stage Track 6 — Universal Cross-GPU (wgpu Vulkan/DX12/Metal + AMD HIP + Apple Metal)
50 tickets: SILICON-151..SILICON-200 into the LOCKED Agora, bringing Whisper ATLAS v2.0 Pure Silicon
to 200 total tickets covering NVIDIA, AMD, Intel, Apple Silicon, and CPU with ZERO llama.cpp!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
from swarm_agora import agora_ledger as L

REPO = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
PLAN_OUT = REPO / "plans" / "silicon_v2_crossgpu_tickets.json"

GROUPS: list[tuple[str, list[tuple[str, str, str, int]]]] = [
    ("Track 6A — Universal wgpu Compute Infrastructure (Vulkan / DX12 / Metal)", [
        ("M", "Multi-vendor wgpu adapter enumerator & backend selector (Vulkan/DX12/Metal)", "atlas/silicon/wgpu/adapters.py", 350),
        ("M", "WGSL shader disk cache, SPIR-V/DXIL/MSL validation & error diagnostics", "atlas/silicon/wgpu/shader_cache.py", 350),
        ("M", "wgpu GPU storage buffer arena, staging ring & async readback pool", "atlas/silicon/wgpu/buffer_arena.py", 355),
        ("M", "Multi-adapter heterogeneous GPU split executor (e.g. NVIDIA + Intel/AMD iGPU)", "atlas/silicon/wgpu/multi_adapter.py", 365),
        ("M", "Workgroup-size & subgroup auto-tuner for AMD RDNA, Intel Xe, Apple M & NVIDIA", "atlas/silicon/wgpu/workgroup_tuner.py", 355),
        ("M", "wgpu command-encoder batching & fused compute-pass pipeline runner", "atlas/silicon/wgpu/cmd_batcher.py", 355),
        ("M", "WGSL `shader-f16` capability detection & automatic FP32 fallback emitter", "atlas/silicon/wgpu/f16_compat.py", 350),
        ("M", "Cross-vendor GPU memory bandwidth & TFLOPS micro-benchmark suite", "atlas/silicon/wgpu/bench_wgpu.py", 350),
        ("M", "wgpu adapter OOM guard, device-lost handler & graceful CPU fallback", "atlas/silicon/wgpu/oom_guard.py", 350),
        ("M", "Track 6A wgpu Infrastructure Gate QA (live on NVIDIA Vulkan + Intel Vulkan)", "tests/silicon/test_silicon_160_track6a_gate.py", 360),
    ]),
    ("Track 6B — Universal WGSL Quantized GGUF Kernels (AMD, Intel, Apple, NVIDIA)", [
        ("L", "WGSL `Q8_0` dequantize & fused `Q8_0xF32` GEMV compute shader", "atlas/silicon/wgpu/kernels/q8_0_wgsl.py", 370),
        ("L", "WGSL `Q4_0` & `Q4_1` fused dequant-GEMV compute shaders", "atlas/silicon/wgpu/kernels/q4_0_q4_1_wgsl.py", 370),
        ("M", "WGSL `Q5_0` & `Q5_1` fused dequant-GEMV compute shaders", "atlas/silicon/wgpu/kernels/q5_0_q5_1_wgsl.py", 360),
        ("L", "WGSL `Q4_K` (256-elem superblock) fused dequant-GEMV compute shader", "atlas/silicon/wgpu/kernels/q4_k_wgsl.py", 385),
        ("L", "WGSL `Q5_K` (256-elem superblock) fused dequant-GEMV compute shader", "atlas/silicon/wgpu/kernels/q5_k_wgsl.py", 375),
        ("L", "WGSL `Q6_K` (256-elem superblock) fused dequant-GEMV compute shader", "atlas/silicon/wgpu/kernels/q6_k_wgsl.py", 385),
        ("L", "WGSL `Q2_K` & `Q3_K` superblock fused dequant-GEMV compute shaders", "atlas/silicon/wgpu/kernels/q2_q3_k_wgsl.py", 375),
        ("L", "WGSL `IQ4_XS` LUT fused dequant-GEMV compute shader (Gemma-4/Qwen4 cross-GPU!)", "atlas/silicon/wgpu/kernels/iq4_xs_wgsl.py", 390),
        ("L", "WGSL `IQ4_NL` non-linear 16-entry LUT fused dequant-GEMV compute shader", "atlas/silicon/wgpu/kernels/iq4_nl_wgsl.py", 375),
        ("L", "WGSL FP16/FP32 tiled prefill GEMM & decode GEMV compute shaders", "atlas/silicon/wgpu/kernels/gemm_wgsl.py", 375),
        ("M", "WGSL fused QKV triple-projection & Gate+Up dual-projection quantized shaders", "atlas/silicon/wgpu/kernels/fused_proj_wgsl.py", 365),
        ("M", "WGSL LM-Head quantized vocab projection & partial top-K argmax shader", "atlas/silicon/wgpu/kernels/lm_head_wgsl.py", 365),
        ("M", "Unified wgpu quantized linear dispatcher (`wgpu_quant_linear`)", "atlas/silicon/wgpu/quant_linear.py", 360),
        ("M", "Cross-vendor quant accuracy suite (NVIDIA Vulkan vs Intel Vulkan vs CPU oracle)", "tests/silicon/test_silicon_174_wgpu_quants.py", 365),
        ("L", "Track 6B WGSL Quantized Kernels Gate QA", "tests/silicon/test_silicon_175_track6b_gate.py", 380),
    ]),
    ("Track 6C — Universal WGSL Transformer, FlashAttention, KV Cache & MoE", [
        ("M", "WGSL Fused RMSNorm (+ Gemma `+1` offset) & QK-Norm compute shaders", "atlas/silicon/wgpu/kernels/rmsnorm_wgsl.py", 360),
        ("M", "WGSL Fused Residual-Add + RMSNorm single-pass compute shader", "atlas/silicon/wgpu/kernels/fused_add_norm_wgsl.py", 355),
        ("M", "WGSL Rotary Position Embedding (RoPE: NeoX, Normal, YaRN, MRoPE) shader", "atlas/silicon/wgpu/kernels/rope_wgsl.py", 365),
        ("M", "WGSL Fused SwiGLU & GeGLU activation compute shaders", "atlas/silicon/wgpu/kernels/swiglu_wgsl.py", 355),
        ("M", "WGSL Causal Softmax with logit soft-capping (Gemma-2/3/4) shader", "atlas/silicon/wgpu/kernels/softmax_wgsl.py", 355),
        ("L", "WGSL FlashAttention-2 Decode shader (GQA / MQA / Sliding Window)", "atlas/silicon/wgpu/kernels/flash_decode_wgsl.py", 385),
        ("L", "WGSL FlashAttention-2 Prefill tiled online-softmax shader", "atlas/silicon/wgpu/kernels/flash_prefill_wgsl.py", 385),
        ("L", "WGSL Paged KV Cache & Q8_0 Quantized KV Cache scatter/gather shaders", "atlas/silicon/wgpu/paged_kv_wgsl.py", 375),
        ("L", "WGSL DeltaNet / Gated-Linear-Attention shader (Qwen3.5/3.6 on AMD/Intel/Mac!)", "atlas/silicon/wgpu/kernels/deltanet_wgsl.py", 380),
        ("L", "WGSL Top-K MoE Router & Hybrid GPU/CPU Expert Dispatcher", "atlas/silicon/wgpu/moe_wgsl.py", 375),
        ("M", "WGSL Top-K / Top-P / Min-P / Temperature GPU Sampler shader", "atlas/silicon/wgpu/kernels/sampler_wgsl.py", 360),
        ("L", "End-to-end wgpu Transformer Block & Generation Smoke Test (NVIDIA + Intel Vulkan)", "tests/silicon/test_silicon_187_wgpu_e2e.py", 375),
        ("L", "Track 6C WGSL Transformer & Attention Gate QA", "tests/silicon/test_silicon_188_track6c_gate.py", 380),
    ]),
    ("Track 6D — AMD ROCm/HIP Bridge, Apple Metal Bridge & Universal Auto-Router", [
        ("L", "CUDA-to-HIP (`.cu` -> `.hip`) compatibility header & runtime transpiler", "atlas/silicon/hip_bridge.py", 375),
        ("L", "AMD `hiprtc` runtime compiler & `amdhip64` dynamic driver loader", "atlas/silicon/hiprtc_driver.py", 375),
        ("L", "Apple Metal (`.metal` / MetalPerformanceShaders) runtime compiler bridge", "atlas/silicon/metal_bridge.py", 375),
        ("L", "Universal `SiliconBackend` trait & auto-router (`cuda -> hip -> metal -> wgpu -> cpu`)", "atlas/silicon/universal_router.py", 380),
        ("M", "CLI `--backend auto|cuda|wgpu|vulkan|dx12|metal|hip|cpu` & `--gpu-adapter` flags", "atlas/silicon/cli_backends.py", 355),
        ("M", "REST `/v1/system/gpus` & `/v1/silicon/backends` multi-vendor discovery endpoint", "atlas/api/silicon_gpu_routes.py", 355),
        ("M", "Dashboard Cross-GPU Adapter Selector & Telemetry Card (NVIDIA/AMD/Intel/Apple)", "atlas/web/gpu_selector_ui.py", 360),
        ("L", "Cross-Vendor Parity Suite (CUDA vs Vulkan NVIDIA vs Vulkan Intel vs DX12 vs CPU)", "tests/silicon/test_silicon_196_cross_vendor_parity.py", 380),
        ("M", "AMD HIP `.cu -> .hip` transpilation & kernel syntax validation test suite", "tests/silicon/test_silicon_197_hip_validation.py", 355),
        ("M", "Apple Metal `.metal` shader syntax & bridge unit test suite", "tests/silicon/test_silicon_198_metal_validation.py", 355),
        ("M", "Universal Cross-GPU Architecture & Hardware Matrix Docs", "docs/CROSS_GPU_PURE_SILICON.md", 345),
        ("L", "WHISPER ATLAS `v2.0` UNIVERSAL PURE SILICON FINAL SIGN-OFF (ALL GPUs, 0% llama.cpp!)", "tests/silicon/test_silicon_200_universal_signoff.py", 420),
    ]),
]


def main() -> None:
    tickets = []
    cur = 151
    for epic, items in GROUPS:
        for tier, title, rel_file, pts in items:
            slug = Path(rel_file).stem
            tickets.append({
                "id": f"SILICON-{cur:03d}",
                "epic": epic,
                "tier": tier,
                "points": pts,
                "title": title,
                "file": rel_file,
                "deliverable": (
                    f"Implement {title} at {rel_file} using our Universal Cross-GPU WGSL bridge "
                    f"(`atlas.silicon.wgpu_driver.get_wgpu_driver()`, verified live on NVIDIA Vulkan & Intel Vulkan) "
                    f"and/or HIP/Metal bridges with ZERO llama.cpp dependency and zero stubs."
                ),
                "acceptance": (
                    f"Real executable pytest test passes on live Vulkan/DX12/CPU hardware for SILICON-{cur:03d} ({slug}) "
                    f"with sealed Ed25519 TEST RECEIPT via runner_cli.py."
                ),
            })
            cur += 1

    assert len(tickets) == 50, f"Expected 50 Cross-GPU tickets, got {len(tickets)}"
    PLAN_OUT.parent.mkdir(parents=True, exist_ok=True)
    PLAN_OUT.write_text(json.dumps({
        "project": "Whisper ATLAS v2.0 — Pure Silicon Track 6: Universal Cross-GPU (AMD / Intel / Apple / NVIDIA)",
        "ticket_count": len(tickets),
        "total_points": sum(t["points"] for t in tickets),
        "id_range": "SILICON-151..SILICON-200",
        "tickets": tickets,
    }, indent=2), encoding="utf-8")

    # Keep Agora LOCKED until Kelly gives the launch word!
    L.set_market_lock(True, "MARKET LOCKED BY KELLY: Whisper ATLAS v2.0 Pure Silicon Universal (200 tickets, SILICON-001..200) stocked and awaiting launch.")
    L.set_claims_lock(True, "CLAIMS LOCKED BY KELLY: Whisper ATLAS v2.0 Pure Silicon Universal (200 tickets, SILICON-001..200) stocked and awaiting launch.")

    conn = L.get_db()
    try:
        for t in tickets:
            tid = t["id"]
            full_path = f"{REPO}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: WHISPER ATLAS v2.0 — PURE SILICON UNIVERSAL (NVIDIA CUDA + AMD/Intel/Apple wgpu Vulkan/DX12/Metal + HIP/Metal — 0% llama.cpp!)\n"
                f"Track: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Cross-GPU Bridge: Use `atlas.silicon.wgpu_driver.get_wgpu_driver()` (verified live on NVIDIA GeForce RTX 3050 Vulkan AND Intel(R) Graphics Vulkan!).\n"
                f"Rules: ZERO llama.cpp / llama-server calls anywhere in atlas/silicon/. Real working code & real GPU/math tests only — zero stubs, zero fake outputs, sealed Ed25519 TEST RECEIPT via runner_cli.py."
            )
            conn.execute(
                """INSERT OR REPLACE INTO bounties
                   (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                   VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))""",
                (tid, "Whisper ATLAS v2.0 Pure Silicon", title, desc, int(t["points"])),
            )
        conn.commit()
        cnt, pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track='Whisper ATLAS v2.0 Pure Silicon' AND status='OPEN'"
        ).fetchone()
    finally:
        conn.close()

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "total_silicon_open": cnt,
        "total_silicon_points": pts,
        "crossgpu_added": len(tickets),
        "plan_file": str(PLAN_OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
