# Whisper ATLAS — Universal Zero-Copy Local AI Inference Engine

> **Point ATLAS at your existing GGUF or Safetensors models and run them in place — zero weight duplication, zero mandatory conversion, full OpenAI & Ollama API compatibility, and a built-in Web Dashboard.**

[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20CUDA-orange.svg)](#architecture)
[![API](https://img.shields.io/badge/API-OpenAI%20%2B%20Ollama-magenta.svg)](#api-endpoints)

---

## Why Whisper ATLAS?

Traditional local model managers force you to **import and copy** 10–40 GB weight files into a proprietary blob store, doubling your disk usage just to test a model. **Whisper ATLAS** eliminates that overhead:

- **Zero-Copy Reference Registration:** Register any existing `.gguf` file, sharded Safetensors folder, or existing **Ollama / LM Studio / HuggingFace Hub** model directory by canonical path. ATLAS stores only lightweight SQLite metadata — **never duplicates or alters your weight files**.
- **Universal Architecture & Quantization Support:**
  - **Dense & MoE Architectures (30+):** Llama 1–4 & Llama-MoE, Qwen 2 / 2.5 / 3 / 3.5 / 3.6 / 4 & MoE, Gemma 2 / 3 / 4 (including 128-expert MoE), DeepSeek-V2/V3, Mistral / Mixtral / Devstral, Phi-3/4, GPT-OSS, Mellum2, OLMoE, Command-R, StarCoder2, Granite, Mamba, RWKV.
  - **Formats & Quantizations:** Safetensors (`FP32`, `FP16`, `BF16`, single & sharded) and GGUF (`F32`, `F16`, `BF16`, `Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ1`–`IQ4_XS`).
- **Hardware-Adaptive Execution (0, 1, or N GPUs):**
  - Automatically detects your hardware: runs on **CPU-only laptops** (`-ngl 0`), **single GPUs** (4 GB to 24 GB+), or **multi-GPU rigs** (automatic layer splitting + dynamic per-GPU VRAM margins + `--cpu-moe` offloading + progressive 4-step OOM backoff ladder).
- **Drop-In OpenAI & Ollama Compatibility:** Works immediately with OpenAI SDKs, Ollama clients, Open WebUI, Continue, and **[Whisper APEX](https://github.com/patrickkellyyoung-ai/whisper-apex)**.
- **Built-In Local Web Dashboard (`http://127.0.0.1:11435`):** Manage models, run one-click **Auto-Scan (Ollama / LM Studio / HuggingFace / Local)**, inspect headers without loading weights, view 2×GPU + CPU placement plans, monitor live VRAM & tokens/sec, and chat with streaming SSE output.
- **Hybrid Rust + Python Core:** Native Rust crate (`atlas_core`) implementing zero-copy mmap readers, K-quant & I-quant decoders (`Q2_K`–`Q6_K`, `IQ2_XS`–`IQ4_XS`), AVX2 SIMD GEMV kernels, MoE dispatcher, and paged KV block pools.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Whisper ATLAS Control Plane (HTTP)                   │
│  Web Dashboard (/) · OpenAI API (/v1/*) · Ollama API (/api/*) · CLI     │
├──────────────────────────────┬──────────────────────────────────────────┤
│  Zero-Copy Virtual Registry  │  Universal Auto-Discovery                │
│  (SQLite reference paths,    │  (Ollama blobs, LM Studio, HF Hub,       │
│   fingerprints, no copies)   │   local GGUF & Safetensors folders)      │
├──────────────────────────────┴──────────────────────────────────────────┤
│                   Universal Tensor & Backend Layer                      │
│  • Rust Core (atlas_core): GGUF/Safetensors mmap, K/I-quant SIMD, MoE   │
│  • TorchCudaModel: Native BF16/FP16 + KV-cached Safetensors on CUDA     │
│  • GgufCudaPlugin: Portable 0/1/N-GPU --fit + --cpu-moe + OOM backoff   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/patrickkellyyoung-ai/whisper-atlas.git
cd whisper-atlas
pip install -e .
# Optional for GPU Safetensors execution:
pip install -e ".[cuda]"
```

### 2. Launch Whisper ATLAS
```bash
atlas serve --host 127.0.0.1 --port 11435
```
Open **[http://127.0.0.1:11435/](http://127.0.0.1:11435/)** in your browser:
1. Go to **Models** → click **Auto-Scan Ollama / LM Studio / HF** (or enter any folder path).
2. Click **Register** on any model (instant, zero disk copies).
3. Go to **Live Chat**, pick your model, and start streaming!

### 3. Optional Native GGUF Engine (`bin/`)
For high-speed multi-GPU execution of large K-quant/I-quant/MoE GGUFs (`Q4_K_M`, `Q6_K`, `IQ4_XS`, Gemma-4, Qwen3.5/4 MoE), place a `llama-server` binary (CUDA, Vulkan, Metal, or CPU) in `whisper_atlas/bin/` or set `ATLAS_GGUF_ENGINE=/path/to/llama-server`. ATLAS discovers it automatically and computes safe VRAM margins for your exact GPU(s).

---

## CLI Commands

```bash
atlas serve [--host 127.0.0.1] [--port 11435]   # Start server + Web Dashboard
atlas discover /path/to/models                  # Scan directories without loading weights
atlas register /path/to/model --alias my-model  # Register by reference (zero-copy)
atlas inspect my-model                          # Header-only tensor & dtype inspection
atlas list                                      # List registered models
atlas unregister my-model                       # Remove from registry (original file untouched)
```

---

## API Endpoints

| Endpoint | Protocol | Description |
|---|---|---|
| `GET /` | Web UI | Local Whisper ATLAS Dashboard |
| `GET /health`, `GET /ready` | Health | Live runtime readiness |
| `GET /v1/models` | OpenAI | List registered models |
| `POST /v1/chat/completions` | OpenAI | Streaming SSE & JSON chat completions |
| `GET /api/tags` | Ollama | Ollama-compatible model listing |
| `POST /api/chat`, `POST /api/generate` | Ollama | Ollama-compatible NDJSON/JSON generation |
| `GET /v1/atlas/models` | ATLAS | Rich registry + load/VRAM status |
| `POST /v1/atlas/discover/auto` | ATLAS | Auto-scan Ollama, LM Studio, HF Hub & local folders |
| `POST /v1/atlas/register` | ATLAS | Zero-copy path registration |
| `GET /v1/atlas/models/{id}/plan` | ATLAS | Multi-GPU + CPU layer placement plan |
| `GET /v1/atlas/models/{id}/compat` | ATLAS | Honest 6-stage compatibility report |
| `GET /v1/atlas/hardware` | ATLAS | Live CPU & multi-GPU VRAM telemetry |

---

## Companion Ecosystem
- **[Whisper APEX](https://github.com/patrickkellyyoung-ai/whisper-apex)** — Standalone autonomous AI coding & computer-use agent studio (uses ATLAS as primary engine + Ollama, llama.cpp, and cloud APIs).
- **[Whisper Suite](https://github.com/patrickkellyyoung-ai/whisper-suite)** — One-click combined distribution packaging **Whisper ATLAS + Whisper APEX** together.

---

## License
MIT License — Copyright (c) 2026 Patrick Kelly Young (WhisperAI Studio).
