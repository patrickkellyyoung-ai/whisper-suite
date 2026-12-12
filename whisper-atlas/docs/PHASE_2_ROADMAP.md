# Whisper ATLAS — Phase 2 Roadmap (Frenzy 3)

This document captures the exact extension points in `whisper_atlas` ready for Phase 2 (Frenzy 3) without breaking existing Phase 1 contracts.

## 1. Mixture-of-Experts (MoE)
- **Architecture Registry**: `atlas/arch/registry.py` & `atlas/arch/compat.py` (`ModelFacts`, `evaluate`).
- **Rust Kernels**: `atlas_core/src/ops/` & `atlas_core/src/cuda/kernels/` — add top-k router softmax + expert-grouped MatMul (`q4_matmul.rs`, `q8_matmul.rs`).

## 2. Paged KV Cache
- **CPU KV Cache**: `atlas_core/src/kv_cache.rs` — extend with block-table indirection (`page_size = 16`).
- **CUDA KV Cache**: `atlas_core/src/cuda/kv_cache.rs` (`CudaKvCache`) — replace contiguous per-layer slab with paged physical blocks + `append_paged` kernel.

## 3. LoRA Adapters
- **Registry**: `atlas/registry.py` (`ModelRegistry`) — store adapter references (no-copy) linked to base `model_id` via `metadata_json`.
- **Execution**: `atlas_core/src/model/block.rs` & `atlas_core/src/cuda/ffi.rs` — add optional low-rank `(A, B)` delta projection on Q/K/V/O.

## 4. Vulkan Backend
- **Backend Registry**: `atlas/backends/registry.py` & `atlas/interfaces.py` — register `vulkan` backend alongside `cpu`, `torch_cuda`, and `native_cuda`.
- **Native Core**: `atlas_core/src/lib.rs` — add `pub mod vulkan;` mirroring `cuda/` RAII context, spirv loader, and C-ABI FFI.

## 5. Multimodal (Vision / Audio Encoders)
- **Sources**: `atlas/sources/gguf_source.py` & `atlas/sources/safetensors_source.py` — expose projector & vision/audio tensor prefixes.
- **API**: `atlas/api/routes_openai.py` — accept multimodal content parts in `/v1/chat/completions`.
