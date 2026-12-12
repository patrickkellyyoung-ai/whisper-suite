# Whisper AI Suite — ATLAS Inference Engine + APEX Autonomous Agent Studio

> **The complete local-first AI platform in one download: [Whisper ATLAS](https://github.com/patrickkellyyoung-ai/whisper-atlas) (Universal Zero-Copy Local AI Inference Engine) + [Whisper APEX](https://github.com/patrickkellyyoung-ai/whisper-apex) (Autonomous AI Agent Studio with 22 Power Tools, Persona Studio & Offline Model Tuning).**

[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#one-click-install--launch)
[![Zero Copy](https://img.shields.io/badge/Models-Zero--Copy%20GGUF%20%2B%20Safetensors-magenta.svg)](#whats-included)

---

## What's Included

| Component | Port | Standalone Repo | Purpose |
|---|---:|---|---|
| **Whisper ATLAS** | `127.0.0.1:11435` | [`patrickkellyyoung-ai/whisper-atlas`](https://github.com/patrickkellyyoung-ai/whisper-atlas) | Zero-copy local AI inference engine for GGUF & Safetensors (30+ dense & MoE architectures, K/I-quants, adaptive 0/1/N-GPU offload, OpenAI + Ollama APIs, Web Dashboard, auto-scans Ollama / LM Studio / HuggingFace) |
| **Whisper APEX** | `127.0.0.1:11436` | [`patrickkellyyoung-ai/whisper-apex`](https://github.com/patrickkellyyoung-ai/whisper-apex) | Flagship autonomous AI agent & dedicated desktop studio window — 22 built-in power tools (FS, PowerShell/Bash/CMD/Python, HTTP/HF Downloads, Git, Web Search, Headless Browser, Zip, Persistent Memory), Persona Studio, per-model offline tuning, Emergency Stop, and live switching across ATLAS, Ollama, llama.cpp, and Cloud APIs |

---

## One-Click Install & Launch

### Windows
```powershell
git clone https://github.com/patrickkellyyoung-ai/whisper-suite.git
cd whisper-suite
python install.py
launch_whisper_suite.bat
```

### Linux / macOS
```bash
git clone https://github.com/patrickkellyyoung-ai/whisper-suite.git
cd whisper-suite
python3 install.py
./launch_whisper_suite.sh
```

`launch_whisper_suite` automatically:
1. Starts **Whisper ATLAS** on [http://127.0.0.1:11435/](http://127.0.0.1:11435/)
2. Starts **Whisper APEX Studio** on [http://127.0.0.1:11436/](http://127.0.0.1:11436/) (pre-wired to ATLAS!)
3. Opens **Whisper APEX Studio** in its own standalone desktop window!

---

## End-to-End Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│               Whisper APEX Studio (Desktop Window :11436)               │
│  Live Chat · Autonomous Agent · 22 Power Tools · Persona Studio · E-Stop│
└───────────────────┬──────────────────────────┬──────────────────────────┘
                    │ Primary (Local)          │ Optional Alt Providers
                    ▼                          ▼
┌────────────────────────────────────┐  ┌─────────────────────────────────┐
│    Whisper ATLAS Engine (:11435)   │  │ Ollama (:11434)                 │
│  • Zero-copy GGUF & Safetensors    │  │ llama.cpp (:8080)               │
│  • 0 / 1 / N-GPU adaptive offload  │  │ Cloud OpenAI-Compatible APIs    │
│  • Ollama / LM Studio / HF scan    │  └─────────────────────────────────┘
└────────────────────────────────────┘
```

---

## Hardware Compatibility
- **CPU-Only Laptops / Servers:** Automatically runs with `-ngl 0` and optimal CPU threads.
- **Single GPU (4 GB – 24 GB+):** Automatically computes safe VRAM headroom (`--fit-target`) and Flash Attention (`-fa on`).
- **Multi-GPU Rigs (e.g. 2× RTX 3050, 2× RTX 3090):** Automatic `--split-mode layer`, per-GPU VRAM margins, `--cpu-moe` expert offloading for huge MoE models, and a 4-step OOM retry ladder.

---

## License
MIT License — Copyright (c) 2026 Patrick Kelly Young (WhisperAI Studio).
