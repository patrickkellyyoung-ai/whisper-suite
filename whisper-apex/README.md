# Whisper APEX — Universal Autonomous AI Agent & Studio

> **A flagship autonomous AI coding, research, and power-user agent studio — powered primarily by [Whisper ATLAS](https://github.com/patrickkellyyoung-ai/whisper-atlas), and compatible out-of-the-box with Ollama, llama.cpp, and any OpenAI-compatible cloud API.**

[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![Tools](https://img.shields.io/badge/Built--In%20Tools-22%20Power%20Tools-magenta.svg)](#22-built-in-agentic--power-user-tools)
[![Providers](https://img.shields.io/badge/Providers-ATLAS%20%7C%20Ollama%20%7C%20llama.cpp%20%7C%20Cloud-green.svg)](#multi-provider-support)

---

## Core Capabilities

- **Multi-Provider Live Model Switching (Zero Restarts):**
  - Primary engine: **[Whisper ATLAS](https://github.com/patrickkellyyoung-ai/whisper-atlas)** (`127.0.0.1:11435`) — auto-discovers all registered local GGUF & Safetensors models.
  - Also connects natively to **Ollama** (`11434`), **llama.cpp (`llama-server`, `8080`)**, and any **OpenAI-compatible Cloud API** (Token Router, OpenRouter, DeepInfra, OpenAI, etc.) with privacy-first local fallback policies.
- **Dedicated Desktop App Window (`apex window`):** Runs in its own standalone dark-mode WhisperAI Studio window (`1360×860`) or in any browser at `http://127.0.0.1:11436`.
- **22 Built-In Agentic & Power-User Tools:** Enabled in **both** Live Chat (automatic multi-round tool loop) and the **Autonomous Agent** runner.
- **Persona Studio & Per-Model Offline Tuning:**
  - Create, edit, switch, and delete unlimited custom personas (System Prompt, Role, Temperature, Top-P, Repeat Penalty, Max Tokens) persisted in WAL SQLite.
  - Fine-tune offline model parameters per model (`Temperature`, `Top-P`, `Repeat Penalty`, `Max Tokens`, `Context Size`, `<think>` reasoning toggle) and unload ATLAS models to free VRAM right from the UI.
- **Safety & Verification First:**
  - Strict authorized workspace boundaries (blocks path traversal).
  - Command risk policy blocking destructive shell commands.
  - Global red **EMERGENCY STOP** latch in the top bar that immediately halts active streams, blocks file writes, and blocks shell execution until reset.
  - Independent verification architecture: builders cannot self-approve tasks, with AST stub detection and anti-test-tampering checks.

---

## 22 Built-In Agentic & Power-User Tools

| Category | Tools |
|---|---|
| **Filesystem** | `list_dir`, `read_file` (line ranges), `write_file`, `edit_file` (targeted replace), `delete_file` |
| **Coding & Search** | `search_code` (regex grep), `find_files` (glob) |
| **Power Shell** | `shell_exec` (**PowerShell**, **Bash**, **CMD**, **Python `-c`**), `run_command` |
| **Downloads & Archives** | `download_file` (HTTP/HTTPS + SHA-256), `download_hf_file` (HuggingFace Hub), `archive_zip` (ZipSlip-safe create/extract), `file_hash` |
| **Git** | `git_status`, `git_diff` |
| **Web & Headless Browser** | `web_search` (live DuckDuckGo, no API key), `http_fetch`, `browser_browse` (headless Edge DOM render) |
| **System & Memory** | `system_info` (OS/CPU/disk/GPU VRAM), `process_list`, `memory_save`, `memory_recall` (persistent WAL SQLite) |

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/patrickkellyyoung-ai/whisper-apex.git
cd whisper-apex
pip install -e .
```

### 2. Launch Whisper APEX Studio
```bash
# Start the APEX Studio server on http://127.0.0.1:11436
apex serve

# In another terminal (or shortcut), open APEX in its own desktop window:
apex window
```

Connect Whisper APEX to:
- **Whisper ATLAS** running on `http://127.0.0.1:11435` (auto-detected)
- **Ollama** running on `http://127.0.0.1:11434` (auto-detected)
- **llama.cpp** running on `http://127.0.0.1:8080` (auto-detected)
- **Cloud API:** Open the **Providers & Cloud** tab and enter your endpoint URL + API key.

---

## Companion Ecosystem
- **[Whisper ATLAS](https://github.com/patrickkellyyoung-ai/whisper-atlas)** — Universal zero-copy local AI inference engine (GGUF + Safetensors).
- **[Whisper Suite](https://github.com/patrickkellyyoung-ai/whisper-suite)** — One-click combined distribution packaging **Whisper ATLAS + Whisper APEX** together.

---

## License
MIT License — Copyright (c) 2026 Patrick Kelly Young (WhisperAI Studio).
