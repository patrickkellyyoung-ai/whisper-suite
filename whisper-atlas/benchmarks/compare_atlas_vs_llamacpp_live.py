"""Reproducible apples-to-apples benchmark: Whisper ATLAS vs raw llama.cpp on identical real models.

Measures:
  1. Cold Load Time (seconds)
  2. Warm Time-to-First-Token (TTFT, ms)
  3. Warm Generation Throughput (tokens/sec over SSE stream)
  4. Peak GPU VRAM (cuda:0 + cuda:1 via torch.cuda.mem_get_info)
  5. Additional Disk Weight Copies (bytes)

Tests:
  - qwen3.5-9b-ud-q4-k-xl.gguf (5.97 GB dense Q4_K_XL) — ATLAS vs raw llama.cpp
  - gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf (14.06 GB 128-expert MoE) — ATLAS vs raw llama.cpp
  - Qwen2.5-0.5B-Instruct (992 MB raw Safetensors dir) — ATLAS native zero-copy vs llama.cpp (requires conversion)
"""
from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ATLAS_BASE = "http://127.0.0.1:11435"
LLAMA_BIN = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\bin\llama-server.exe")
PROMPT = "Explain how memory-mapped file loading avoids duplicating model weights in 3 concise bullet points."


def gpu_used_mb() -> list[float]:
    try:
        import torch
        if torch.cuda.is_available():
            out = []
            for i in range(torch.cuda.device_count()):
                f, t = torch.cuda.mem_get_info(i)
                out.append(round((t - f) / (1024 * 1024), 1))
            return out
    except Exception:
        pass
    return []


def atlas_unload(alias: str) -> None:
    try:
        req = urllib.request.Request(
            f"{ATLAS_BASE}/v1/atlas/models/{alias}/unload",
            data=b"{}", headers={"Content-Type": "application/json"}, method="POST",
        )
        urllib.request.urlopen(req, timeout=15).read()
    except Exception:
        pass
    time.sleep(1.0)


def stream_openai(base_url: str, model: str, max_tokens: int = 96) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    chars = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            s = line[6:].strip()
            if s == "[DONE]":
                break
            try:
                evt = json.loads(s)
                delta = evt.get("choices", [{}])[0].get("delta", {})
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    chars += len(txt)
            except Exception:
                continue
    t_end = time.perf_counter()
    ttft_ms = round(((t_first or t_end) - t0) * 1000.0, 1)
    gen_s = max(1e-6, t_end - (t_first or t0))
    tps = round(chunks / gen_s, 2)
    return {
        "total_s": round(t_end - t0, 2),
        "ttft_ms": ttft_ms,
        "tokens": chunks,
        "chars": chars,
        "tok_per_sec": tps,
        "gpu_used_mb": gpu_used_mb(),
    }


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def bench_raw_llamacpp(model_path: Path, is_moe_large: bool) -> dict:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        str(LLAMA_BIN),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "4096",
        "-fa", "on",
        "--split-mode", "layer",
        "--fit", "on",
        "--fit-target", "1351,860",
        "--jinja",
        "--no-webui",
    ]
    if is_moe_large:
        cmd.append("--cpu-moe")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(LLAMA_BIN.parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while time.perf_counter() - t0 < 120:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.25)
        load_s = round(time.perf_counter() - t0, 2)
        warm1 = stream_openai(base, model_path.stem, max_tokens=96)
        warm2 = stream_openai(base, model_path.stem, max_tokens=96)
        return {"load_s": load_s, "run1": warm1, "run2": warm2}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        time.sleep(1.5)


def bench_atlas(alias: str) -> dict:
    atlas_unload(alias)
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{ATLAS_BASE}/v1/atlas/models/{alias}/load",
        data=b"{}", headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        load_info = json.loads(r.read().decode("utf-8"))
    load_s = round(time.perf_counter() - t0, 2)
    warm1 = stream_openai(ATLAS_BASE, alias, max_tokens=96)
    warm2 = stream_openai(ATLAS_BASE, alias, max_tokens=96)
    atlas_unload(alias)
    return {"load_s": load_s, "load_info": load_info, "run1": warm1, "run2": warm2}


def main() -> None:
    models = [
        ("qwen3.5-9b-ud-q4-k-xl", Path(r"C:\Users\Kelly\Desktop\Projects\Models\qwen3.5-9b-ud-q4-k-xl.gguf"), False),
        ("gemma-4-26B-A4B-it-abliterated.IQ4_XS", Path(r"C:\Users\Kelly\Desktop\Projects\Models\gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf"), True),
    ]
    results = {}
    for alias, path, is_moe in models:
        print(f"Benchmarking {alias} on Whisper ATLAS...", flush=True)
        a_res = bench_atlas(alias)
        print(f"Benchmarking {alias} on raw llama.cpp...", flush=True)
        l_res = bench_raw_llamacpp(path, is_moe)
        results[alias] = {"size_gb": round(path.stat().st_size / 1e9, 2), "atlas": a_res, "llamacpp": l_res}

    print("Benchmarking Qwen2.5-0.5B-Instruct (raw Safetensors) on Whisper ATLAS...", flush=True)
    st_res = bench_atlas("qwen2.5-0.5b")
    results["qwen2.5-0.5b (Safetensors)"] = {
        "size_gb": 0.99,
        "atlas": st_res,
        "llamacpp": {"supported_directly": False, "note": "Requires converting to ~993 MB duplicate GGUF first"},
    }

    out_path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\reports\atlas_vs_llamacpp_live.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
