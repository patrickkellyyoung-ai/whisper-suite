"""Stage Whisper ATLAS v2.0 Pure Silicon (150 tickets: SILICON-001..150) into the LOCKED Agora.

Every GPU kernel ticket uses `atlas.silicon.nvrtc_driver.get_driver()` (verified live on 2x RTX 3050 sm_86)
to compile original CUDA C++ (.cu) kernels at runtime via NVRTC with ZERO llama.cpp and ZERO nvcc!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
from swarm_agora import agora_ledger as L

REPO = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
PLAN_OUT = REPO / "plans" / "silicon_v2_tickets.json"

GROUPS: list[tuple[str, list[tuple[str, str, str, int]]]] = [
    ("Track 1 — NVRTC Runtime CUDA Compiler & Multi-GPU Infrastructure", [
        ("M", "NVRTC PTX disk cache with arch/version invalidation & stats", "atlas/silicon/ptx_cache.py", 345),
        ("M", "Multi-GPU CUDA stream pool & async event sync manager", "atlas/silicon/streams.py", 350),
        ("M", "Pinned host-memory staging pool for async H2D/D2H DMA transfers", "atlas/silicon/pinned_dma.py", 350),
        ("M", "GPU device capability & warp/SM occupancy auto-tuner", "atlas/silicon/occupancy.py", 345),
        ("M", "CUDA Graph capture & replay wrapper for low-latency decode steps", "atlas/silicon/cuda_graphs.py", 360),
        ("M", "Zero-copy VRAM slab allocator & fragmentation monitor", "atlas/silicon/vram_arena.py", 355),
        ("M", "Multi-GPU peer-to-peer / staged activation transfer (`cuda:0 <-> cuda:1`)", "atlas/silicon/gpu_p2p.py", 355),
        ("M", "CUDA kernel micro-benchmark harness (GB/s bandwidth & TFLOPS)", "atlas/silicon/bench_harness.py", 345),
        ("M", "FP16 / BF16 / FP32 device conversion CUDA `.cu` kernels", "atlas/silicon/kernels/cast_cu.py", 345),
        ("M", "Warp-level shuffle reduction & block-wide sum/max `.cuh` snippets", "atlas/silicon/kernels/warp_ops.py", 345),
        ("M", "Elementwise fused add-residual & scale CUDA `.cu` kernels", "atlas/silicon/kernels/residual_cu.py", 340),
        ("M", "Fused copy-transpose & contiguous layout CUDA `.cu` kernels", "atlas/silicon/kernels/layout_cu.py", 345),
        ("M", "In-place embedding table lookup CUDA `.cu` kernel (FP16/BF16/Q8_0)", "atlas/silicon/kernels/embed_cu.py", 350),
        ("M", "CPU-resident large embedding streaming fetcher (Qwen4/Gemma-4 RAM table)", "atlas/silicon/cpu_embed_stream.py", 355),
        ("M", "Kernel compilation error formatter with `.cu` line-number context", "atlas/silicon/nvrtc_diag.py", 340),
        ("M", "Deterministic GPU seed & Philox RNG CUDA `.cu` kernel for sampling", "atlas/silicon/kernels/rng_cu.py", 345),
        ("M", "Multi-GPU VRAM headroom & safe-fit layer planner v2", "atlas/silicon/fit_planner.py", 350),
        ("M", "CPU fallback dispatcher when running on 0-GPU laptops", "atlas/silicon/cpu_fallback.py", 345),
        ("M", "NVRTC multi-GPU concurrent launch stress test", "tests/silicon/test_silicon_019_multigpu.py", 345),
        ("M", "Track 1 Infrastructure Gate QA", "tests/silicon/test_silicon_020_track1_gate.py", 355),
    ]),
    ("Track 2 — Native Quantized GGUF CUDA Kernels (Zero llama.cpp)", [
        ("L", "CUDA `.cu` Q8_0 dequantize & fused Q8_0×F32 GEMV kernel", "atlas/silicon/kernels/q8_0_cu.py", 370),
        ("L", "CUDA `.cu` Q4_0 dequantize & fused Q4_0×F32 GEMV kernel", "atlas/silicon/kernels/q4_0_cu.py", 370),
        ("M", "CUDA `.cu` Q4_1 & Q5_0 dequantize + fused GEMV kernels", "atlas/silicon/kernels/q4_1_q5_0_cu.py", 355),
        ("M", "CUDA `.cu` Q5_1 dequantize & fused GEMV kernel", "atlas/silicon/kernels/q5_1_cu.py", 350),
        ("L", "CUDA `.cu` Q4_K (256-elem superblock) fused dequant-GEMV kernel", "atlas/silicon/kernels/q4_k_cu.py", 380),
        ("L", "CUDA `.cu` Q5_K (256-elem superblock) fused dequant-GEMV kernel", "atlas/silicon/kernels/q5_k_cu.py", 375),
        ("L", "CUDA `.cu` Q6_K (256-elem superblock) fused dequant-GEMV kernel", "atlas/silicon/kernels/q6_k_cu.py", 380),
        ("L", "CUDA `.cu` Q3_K superblock fused dequant-GEMV kernel", "atlas/silicon/kernels/q3_k_cu.py", 370),
        ("L", "CUDA `.cu` Q2_K superblock fused dequant-GEMV kernel", "atlas/silicon/kernels/q2_k_cu.py", 370),
        ("L", "CUDA `.cu` IQ4_XS lookup-table & fused dequant-GEMV kernel (Gemma-4/Qwen4!)", "atlas/silicon/kernels/iq4_xs_cu.py", 390),
        ("L", "CUDA `.cu` IQ4_NL non-linear 16-entry LUT fused GEMV kernel", "atlas/silicon/kernels/iq4_nl_cu.py", 375),
        ("M", "CUDA `.cu` IQ3_XXS / IQ3_S grid dequantize kernel", "atlas/silicon/kernels/iq3_cu.py", 365),
        ("M", "CUDA `.cu` IQ2_XXS / IQ2_XS grid dequantize kernel", "atlas/silicon/kernels/iq2_cu.py", 365),
        ("M", "CUDA `.cu` BF16 & FP16 tiled GEMV kernel for decode (M=1..8)", "atlas/silicon/kernels/bf16_gemv_cu.py", 360),
        ("L", "CUDA `.cu` batched prefill GEMM (Q4_K/Q6_K/IQ4_XS dequant -> FP16 Tensor Core)", "atlas/silicon/kernels/quant_gemm_prefill.py", 380),
        ("M", "CUDA `.cu` on-the-fly activation quantization (F32 -> Q8_1) for DP4A dot products", "atlas/silicon/kernels/q8_1_act_cu.py", 365),
        ("L", "CUDA `.cu` `__dp4a` int8 warp-dot-product accelerated Q4_K×Q8_1 kernel", "atlas/silicon/kernels/dp4a_q4k_cu.py", 385),
        ("L", "CUDA `.cu` `__dp4a` int8 warp-dot-product accelerated Q8_0×Q8_1 kernel", "atlas/silicon/kernels/dp4a_q8_cu.py", 375),
        ("M", "CUDA `.cu` fused QKV triple-projection quantized linear kernel", "atlas/silicon/kernels/fused_qkv_cu.py", 360),
        ("M", "CUDA `.cu` fused Gate+Up dual-projection quantized MLP kernel", "atlas/silicon/kernels/fused_gate_up_cu.py", 360),
        ("M", "CUDA `.cu` fused LM-Head quantized vocab projection + top-K pre-filter", "atlas/silicon/kernels/lm_head_cu.py", 360),
        ("M", "Unified quantized linear dispatcher (`quant_linear(x, qweight, qtype)`)", "atlas/silicon/quant_linear.py", 355),
        ("M", "Raw GGUF packed-block GPU uploader (zero CPU dequant on load!)", "atlas/silicon/gguf_gpu_loader.py", 360),
        ("M", "GGUF block-size & byte-stride validator for all 18 GGML tensor types", "atlas/silicon/ggml_types.py", 345),
        ("M", "CPU reference decoders for Q4_K, Q6_K, IQ4_XS, IQ4_NL mathematical oracle", "atlas/silicon/ref_dequant.py", 350),
        ("M", "Bit-exact numerical accuracy suite: Q4_0 / Q8_0 / Q4_1 / Q5_0 / Q5_1", "tests/silicon/test_silicon_046_legacy_quants.py", 350),
        ("M", "Bit-exact numerical accuracy suite: Q2_K / Q3_K / Q4_K / Q5_K / Q6_K", "tests/silicon/test_silicon_047_k_quants.py", 355),
        ("M", "Bit-exact numerical accuracy suite: IQ4_XS / IQ4_NL / IQ3 / IQ2", "tests/silicon/test_silicon_048_i_quants.py", 355),
        ("M", "DP4A vs FP32 dequant-GEMV accuracy & bandwidth benchmark", "tests/silicon/test_silicon_049_dp4a_bench.py", 355),
        ("M", "Prefill GEMM (M=1..512) accuracy & throughput verification", "tests/silicon/test_silicon_050_prefill_gemm.py", 355),
        ("M", "Fused QKV & Gate+Up numerical equivalence tests", "tests/silicon/test_silicon_051_fused_proj.py", 350),
        ("M", "Real GGUF tensor load & GPU GEMV test against `qwen3.5-9b` header/blocks", "tests/silicon/test_silicon_052_real_gguf_blocks.py", 360),
        ("M", "Real IQ4_XS GPU GEMV test against `gemma-4-26B` / `Qwen4-35B` blocks", "tests/silicon/test_silicon_053_real_iq4xs.py", 360),
        ("M", "Memory bandwidth roof-line profiler across all quantized CUDA kernels", "benchmarks/silicon_quant_bandwidth.py", 350),
        ("L", "Track 2 Quantized GGUF CUDA Kernels Gate QA", "tests/silicon/test_silicon_055_track2_gate.py", 375),
    ]),
    ("Track 3 — Native Transformer, FlashAttention, Paged KV & MoE CUDA Kernels", [
        ("M", "CUDA `.cu` Fused RMSNorm (FP32/FP16/BF16) + Gemma `+1` weight offset mode", "atlas/silicon/kernels/rmsnorm_cu.py", 355),
        ("M", "CUDA `.cu` Fused LayerNorm + QK-Norm (for Qwen3/3.5/Gemma-4)", "atlas/silicon/kernels/qknorm_cu.py", 355),
        ("M", "CUDA `.cu` Fused Residual-Add + RMSNorm single-pass kernel", "atlas/silicon/kernels/fused_add_norm_cu.py", 355),
        ("M", "CUDA `.cu` Rotary Position Embedding (RoPE: NeoX, Normal, YaRN, NTK, MRoPE)", "atlas/silicon/kernels/rope_cu.py", 365),
        ("M", "CUDA `.cu` Fused SiLU×Gate (SwiGLU) & GeLU×Gate (GeGLU) activation kernels", "atlas/silicon/kernels/swiglu_cu.py", 355),
        ("M", "CUDA `.cu` Causal Softmax with logit soft-capping (Gemma-2/3/4)", "atlas/silicon/kernels/softmax_cap_cu.py", 355),
        ("L", "CUDA `.cu` FlashAttention-2 Decode kernel (GQA / MQA / Sliding Window)", "atlas/silicon/kernels/flash_decode_cu.py", 385),
        ("L", "CUDA `.cu` FlashAttention-2 Prefill kernel (tiled online softmax)", "atlas/silicon/kernels/flash_prefill_cu.py", 385),
        ("L", "CUDA `.cu` Paged KV Cache manager & block-table scatter/gather kernel", "atlas/silicon/paged_kv.py", 375),
        ("L", "CUDA `.cu` Q8_0 Quantized KV Cache (2× longer context on 6 GB GPUs!)", "atlas/silicon/kv_q8_cu.py", 375),
        ("M", "CUDA `.cu` Multi-head GQA KV-repeat zero-copy strided indexing", "atlas/silicon/gqa_attn.py", 355),
        ("M", "CUDA `.cu` Linear-Attention / DeltaNet / Gated-Recurrent kernel (Qwen3.5/3.6!)", "atlas/silicon/kernels/deltanet_cu.py", 380),
        ("M", "CUDA `.cu` Top-K Softmax MoE Gate Router (8..256 experts)", "atlas/silicon/kernels/moe_router_cu.py", 365),
        ("L", "Hybrid GPU/CPU MoE Expert Dispatcher (hot experts in VRAM, cold in pinned RAM)", "atlas/silicon/moe_hybrid.py", 380),
        ("M", "AVX2/Rust CPU MoE expert executor for RAM-offloaded experts (`atlas_core`)", "atlas_core/src/moe_cpu_exec.rs", 375),
        ("M", "MoE Shared-Expert + Routed-Expert parallel accumulator", "atlas/silicon/moe_shared.py", 355),
        ("M", "CUDA `.cu` Top-K / Top-P / Min-P / Temperature / Repetition-Penalty Sampler", "atlas/silicon/kernels/sampler_cu.py", 360),
        ("M", "Grammar / JSON-Schema constrained token mask kernel (for tool calls)", "atlas/silicon/grammar_mask.py", 355),
        ("M", "Live Activation Steering Hook inside transformer blocks (Frontier #2!)", "atlas/silicon/steering.py", 360),
        ("M", "MoE Expert Activity Profiler & Dead-Expert Pruner (Frontier #4!)", "atlas/silicon/moe_pruner.py", 360),
        ("M", "Multi-GPU Pipeline-Parallel Layer Split Executor (`cuda:0 -> cuda:1`)", "atlas/silicon/pipeline_split.py", 365),
        ("M", "Unified Transformer Layer Block (Dense + MoE + Hybrid Attention)", "atlas/silicon/transformer_block.py", 365),
        ("M", "RMSNorm, QK-Norm, RoPE & SwiGLU CUDA verification tests", "tests/silicon/test_silicon_078_norm_rope.py", 350),
        ("M", "FlashAttention-2 Decode & Prefill vs PyTorch SDPA accuracy tests", "tests/silicon/test_silicon_079_flash_attn.py", 360),
        ("M", "Paged KV Cache & Q8_0 KV Cache equivalence & memory-savings tests", "tests/silicon/test_silicon_080_paged_kv.py", 355),
        ("M", "MoE Router & Hybrid GPU/CPU Expert Dispatch tests", "tests/silicon/test_silicon_081_moe.py", 355),
        ("M", "DeltaNet / Gated-Linear-Attention CUDA verification tests", "tests/silicon/test_silicon_082_deltanet.py", 355),
        ("M", "Live Activation Steering & MoE Pruner tests", "tests/silicon/test_silicon_083_frontier.py", 350),
        ("M", "Sampler (Top-K/Top-P/Min-P/Temp) & JSON Grammar Mask tests", "tests/silicon/test_silicon_084_sampler.py", 350),
        ("L", "Track 3 Transformer, Attention & MoE Gate QA", "tests/silicon/test_silicon_085_track3_gate.py", 375),
    ]),
    ("Track 4 — Zero-Copy GGUF Architecture Runners, Tokenizer & 5-Slot Swarm Batching", [
        ("L", "Zero-copy `mmap` GGUF v2/v3 metadata & tensor-offset parser v2", "atlas/silicon/gguf_reader_v2.py", 360),
        ("L", "Native GGUF BPE / SentencePiece / WordPiece Tokenizer (from GGUF metadata!)", "atlas/silicon/gguf_tokenizer.py", 370),
        ("M", "Jinja-lite Chat Template Engine (ChatML, Qwen3/4, Gemma-4, Llama-3, Mistral)", "atlas/silicon/chat_templates.py", 355),
        ("M", "Reasoning `<think>...</think>` & tool-call `<tool_call>` stream parser", "atlas/silicon/stream_parser.py", 350),
        ("L", "Pure-Silicon Llama / Mistral / Devstral GGUF Model Runner", "atlas/silicon/models/llama_runner.py", 370),
        ("L", "Pure-Silicon Qwen2 / Qwen2.5 / Qwen3 / Qwen3.5 Dense GGUF Runner", "atlas/silicon/models/qwen_dense_runner.py", 375),
        ("L", "Pure-Silicon Qwen3.5/3.6/Qwen4 MoE GGUF Runner (with RAM expert offload)", "atlas/silicon/models/qwen_moe_runner.py", 385),
        ("L", "Pure-Silicon Gemma-2 / Gemma-3 / Gemma-4 MoE GGUF Runner (per-layer embd)", "atlas/silicon/models/gemma4_runner.py", 385),
        ("M", "Pure-Silicon DeepSeek-V2/V3 & Phi-3/4 GGUF Runner", "atlas/silicon/models/deepseek_phi_runner.py", 365),
        ("M", "Universal Architecture Auto-Detector & Weight Name Mapper", "atlas/silicon/arch_mapper.py", 355),
        ("L", "Continuous Batching Scheduler (5+ concurrent swarm slots with Paged KV!)", "atlas/silicon/continuous_batch.py", 380),
        ("M", "Prefix KV Cache Reuse (instant TTFT on shared system prompts for swarm!)", "atlas/silicon/prefix_cache.py", 365),
        ("L", "Automatic Speculative Decoding Engine (`0.5B` draft + `35B` target, Frontier #3!)", "atlas/silicon/speculative.py", 380),
        ("M", "Multi-GPU Dynamic Layer-Offload Optimizer & 4-Step OOM Backoff v2", "atlas/silicon/oom_backoff_v2.py", 355),
        ("M", "Pure-Silicon Unified Engine Facade (`AtlasPureSiliconEngine`)", "atlas/silicon/engine.py", 370),
        ("M", "Streaming token generator with exact TTFT, tok/s & VRAM telemetry", "atlas/silicon/telemetry.py", 345),
        ("M", "LoRA Adapter live runtime loader (`Base GGUF + LoRA` — Frontier #1!)", "atlas/silicon/lora_runtime.py", 365),
        ("M", "Lossless BF16/FP16 Exponent-Aware Streaming Compressor (WhisperCodec!)", "atlas/silicon/bf16_codec.py", 365),
        ("M", "Model warm-swapper (zero-leak VRAM release & instant switch)", "atlas/silicon/hot_swap.py", 350),
        ("M", "Request cancellation & abort-mid-generation handler", "atlas/silicon/cancellation.py", 345),
        ("M", "GGUF Tokenizer exact-token match test vs HuggingFace tokenizers", "tests/silicon/test_silicon_106_tokenizer.py", 355),
        ("M", "Chat template & `<think>`/`<tool_call>` parsing tests", "tests/silicon/test_silicon_107_templates.py", 345),
        ("M", "Qwen & Llama Pure-Silicon synthetic-GGUF end-to-end forward tests", "tests/silicon/test_silicon_108_dense_e2e.py", 360),
        ("M", "Gemma-4 & Qwen4 MoE Pure-Silicon synthetic-GGUF forward tests", "tests/silicon/test_silicon_109_moe_e2e.py", 360),
        ("M", "5-Slot Continuous Batching concurrent stress test", "tests/silicon/test_silicon_110_batch5.py", 360),
        ("M", "Prefix KV Cache hit-rate & TTFT speedup test", "tests/silicon/test_silicon_111_prefix_cache.py", 350),
        ("M", "Speculative Decoding exact-distribution & speedup test", "tests/silicon/test_silicon_112_speculative.py", 360),
        ("M", "Live LoRA Adapter & BF16 Lossless Codec round-trip tests", "tests/silicon/test_silicon_113_lora_codec.py", 355),
        ("M", "VRAM zero-leak hot-swap stress test (10 consecutive load/unloads)", "tests/silicon/test_silicon_114_hotswap.py", 350),
        ("L", "Track 4 Zero-Copy GGUF Engine & Batching Gate QA", "tests/silicon/test_silicon_115_track4_gate.py", 375),
    ]),
    ("Track 5 — Evict llama.cpp, Dashboard Controls & Pure-Silicon Benchmark Proof", [
        ("L", "Switch `atlas/api/app.py` default GGUF backend to `AtlasPureSiliconEngine`", "atlas/silicon/app_integration.py", 370),
        ("M", "Remove `bin/llama-server.exe` requirement & add `--backend silicon|auto` flag", "atlas/silicon/backend_selector.py", 350),
        ("M", "Expose Live Activation Steering Sliders API (`/v1/atlas/steering`)", "atlas/silicon/api_steering.py", 350),
        ("M", "Expose Speculative Decoding & Q8 KV Cache toggles in API & CLI", "atlas/silicon/api_perf_toggles.py", 345),
        ("M", "Expose MoE Expert Activity & Pruner API (`/v1/atlas/moe/profile`)", "atlas/silicon/api_moe_profile.py", 350),
        ("M", "Dashboard UI: Pure-Silicon Engine badge, Steering Sliders & Speculative toggle", "dashboard/silicon_controls.js", 355),
        ("M", "Dashboard UI: Live PTX Cache, Per-GPU Bandwidth & Slot Utilization Monitor", "dashboard/silicon_telemetry.js", 350),
        ("M", "CLI: `atlas silicon doctor` (NVRTC, GPU sm_XX, PTX cache, bandwidth check)", "atlas/silicon/cli_doctor.py", 345),
        ("M", "CLI: `atlas silicon bench <alias>` (native Pure-Silicon TTFT & tok/s)", "atlas/silicon/cli_bench.py", 345),
        ("M", "CLI: `atlas compress <safetensors>` (lossless BF16 WhisperCodec tool)", "atlas/silicon/cli_compress.py", 350),
        ("M", "CLI: `atlas prune-moe <gguf>` (profile & prune dead MoE experts)", "atlas/silicon/cli_prune.py", 355),
        ("M", "OpenAI `/v1/embeddings` endpoint powered by Pure-Silicon engine", "atlas/silicon/api_embeddings.py", 350),
        ("M", "OpenAI structured JSON `response_format` via Pure-Silicon grammar mask", "atlas/silicon/api_json_mode.py", 350),
        ("M", "OpenAI parallel tool-calling support in Pure-Silicon engine", "atlas/silicon/api_tools.py", 355),
        ("M", "Ollama `/api/chat` & `/api/generate` Pure-Silicon streaming compatibility", "atlas/silicon/ollama_compat_v2.py", 350),
        ("M", "Swarm `:18950` 5-slot `--profile swarm` Pure-Silicon verification test", "tests/silicon/test_silicon_131_swarm_18950.py", 360),
        ("M", "Real-model Pure-Silicon smoke test on `qwen3.5-9b-ud-q4-k-xl.gguf`", "tests/silicon/test_silicon_132_live_qwen35.py", 370),
        ("M", "Real-model Pure-Silicon smoke test on `gemma-4-26B` (IQ4_XS MoE)", "tests/silicon/test_silicon_133_live_gemma4.py", 370),
        ("M", "Real-model Pure-Silicon smoke test on `Qwen4-35B-A3B` (33.58 GB MoE)", "tests/silicon/test_silicon_134_live_qwen4.py", 375),
        ("M", "Zero-`llama.cpp` Independence Audit (all Pure-Silicon tests pass with `bin/` absent!)", "tests/silicon/test_silicon_135_zero_llamacpp.py", 375),
        ("M", "Logit-parity & coherence verification vs reference outputs", "tests/silicon/test_silicon_136_coherence.py", 360),
        ("M", "Long-context (8K/32K) Q8_0 KV Cache VRAM & stability test", "tests/silicon/test_silicon_137_long_ctx.py", 355),
        ("M", "Head-to-head live benchmark: Pure-Silicon ATLAS vs Ollama vs Raw llama.cpp", "benchmarks/pure_silicon_vs_all.py", 365),
        ("M", "Zero-stub & CUDA-kernel authenticity audit across `atlas/silicon/`", "tests/silicon/test_silicon_139_stub_audit.py", 350),
        ("M", "PTX cache cold vs warm startup latency benchmark", "benchmarks/ptx_cache_bench.py", 340),
        ("M", "Whisper ATLAS `v2.0` Pure-Silicon Architecture Guide (`docs/PURE_SILICON.md`)", "docs/PURE_SILICON.md", 345),
        ("M", "CUDA Kernel Developer & Quantization Reference (`docs/CUDA_KERNELS.md`)", "docs/CUDA_KERNELS.md", 345),
        ("M", "Updated `README.md` with Pure-Silicon 0%-`llama.cpp` architecture & benchmarks", "docs/README_V2_DRAFT.md", 345),
        ("M", "Whisper ATLAS `v2.0` Pure-Silicon Release Packager (0 `llama-server.exe`!)", "scripts/package_atlas_v2_silicon.py", 355),
        ("M", "Clean-room `v2.0` Pure-Silicon installation test", "tests/silicon/test_silicon_145_clean_install.py", 355),
        ("M", "Cross-engine regression suite (v1.0 Safetensors + v2.0 Pure-Silicon GGUF)", "tests/silicon/test_silicon_146_regressions.py", 355),
        ("M", "Multi-GPU thermal & sustained 60-second decode stability test", "tests/silicon/test_silicon_147_sustained.py", 355),
        ("M", "Security & malformed-GGUF crash-resistance fuzz test", "tests/silicon/test_silicon_148_gguf_fuzz.py", 355),
        ("M", "Final `v2.0` Release Notes & SHA-256 manifest generator", "scripts/generate_v2_release_notes.py", 340),
        ("L", "WHISPER ATLAS `v2.0` PURE SILICON FINAL RELEASE SIGN-OFF (0% llama.cpp!)", "tests/silicon/test_silicon_150_v2_signoff.py", 400),
    ]),
]


def main() -> None:
    tickets = []
    cur = 1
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
                "deliverable": f"Implement {title} at {rel_file} using our NVRTC runtime CUDA bridge (`atlas.silicon.nvrtc_driver.get_driver()`) with ZERO llama.cpp dependency and zero stubs.",
                "acceptance": f"Real executable pytest/cargo test passes on live CUDA/CPU hardware for SILICON-{cur:03d} ({slug}) with sealed Ed25519 TEST RECEIPT via runner_cli.py.",
            })
            cur += 1

    assert len(tickets) == 150, f"Expected 150 Pure Silicon tickets, got {len(tickets)}"
    PLAN_OUT.parent.mkdir(parents=True, exist_ok=True)
    PLAN_OUT.write_text(json.dumps({
        "project": "Whisper ATLAS v2.0 — Pure Silicon (100% Native NVRTC CUDA GGUF Engine, Zero llama.cpp)",
        "ticket_count": len(tickets),
        "total_points": sum(t["points"] for t in tickets),
        "id_range": "SILICON-001..SILICON-150",
        "tickets": tickets,
    }, indent=2), encoding="utf-8")

    # Keep Agora LOCKED until Kelly says go!
    L.set_market_lock(True, "MARKET LOCKED BY KELLY: Whisper ATLAS v2.0 Pure Silicon (150 tickets, SILICON-001..150) stocked and awaiting launch.")
    L.set_claims_lock(True, "CLAIMS LOCKED BY KELLY: Whisper ATLAS v2.0 Pure Silicon (150 tickets, SILICON-001..150) stocked and awaiting launch.")

    conn = L.get_db()
    try:
        for t in tickets:
            tid = t["id"]
            full_path = f"{REPO}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: WHISPER ATLAS v2.0 — PURE SILICON (100% Native NVRTC CUDA GGUF Engine — Evicting llama.cpp!)\n"
                f"Track: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"CUDA Bridge: Use `atlas.silicon.nvrtc_driver.get_driver()` (verified live on 2x RTX 3050 sm_86 with nvrtc64_120_0.dll + nvcuda.dll — zero nvcc needed!).\n"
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
        "silicon_stocked_open": cnt,
        "silicon_points": pts,
        "plan_file": str(PLAN_OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
