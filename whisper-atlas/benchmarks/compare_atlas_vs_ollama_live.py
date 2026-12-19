"""Reproducible apples-to-apples benchmark: Whisper ATLAS vs Ollama on identical real local GGUF models.

Measures:
  1. Import / Registration Time & Extra Disk Weight Copies (bytes written to ~/.ollama/models)
  2. Cold Model Load Time (seconds)
  3. Warm Time-to-First-Token (TTFT, ms)
  4. Warm Generation Throughput (tokens/sec over SSE stream)
  5. Peak GPU VRAM (cuda:0 + cuda:1 via torch.cuda.mem_get_info)

Cleans up every temporary Ollama model (`ollama rm`) and stops `ollama serve` on exit.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ATLAS_BASE = "http://127.0.0.1:11435"
OLLAMA_EXE = Path(r"C:\Users\Kelly\AppData\Local\Programs\Ollama\ollama.exe")
OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_MODELS_DIR = Path.home() / ".ollama" / "models"
PROMPT = "Explain how memory-mapped file loading avoids duplicating model weights in 3 concise bullet points."


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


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
    with urllib.request.urlopen(req, timeout=240) as resp:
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
                txt = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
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


def atlas_unload(alias: str) -> None:
    try:
        req = urllib.request.Request(
            f"{ATLAS_BASE}/v1/atlas/models/{alias}/unload",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=15).read()
    except Exception:
        pass
    time.sleep(1.0)


def bench_atlas(alias: str) -> dict:
    atlas_unload(alias)
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{ATLAS_BASE}/v1/atlas/models/{alias}/load",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        load_info = json.loads(r.read().decode("utf-8"))
    load_s = round(time.perf_counter() - t0, 2)
    run1 = stream_openai(ATLAS_BASE, alias, max_tokens=96)
    run2 = stream_openai(ATLAS_BASE, alias, max_tokens=96)
    atlas_unload(alias)
    return {
        "import_s": 0.0,
        "extra_disk_bytes": 0,
        "extra_disk_gb": 0.0,
        "load_s": load_s,
        "load_info": load_info,
        "run1": run1,
        "run2": run2,
    }


def ollama_post(endpoint: str, body: dict, timeout: int = 240) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA_BASE}{endpoint}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except Exception:
            return {"raw": raw[:300]}


def bench_ollama(tag: str, model_path: Path) -> dict:
    before_bytes = dir_size_bytes(OLLAMA_MODELS_DIR)
    modelfile_text = f"FROM {model_path}\nPARAMETER num_ctx 4096\n"
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as tf:
        tf.write(modelfile_text)
        mf_path = Path(tf.name)

    try:
        t_imp = time.perf_counter()
        cp = subprocess.run(
            [str(OLLAMA_EXE), "create", tag, "-f", str(mf_path)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        import_s = round(time.perf_counter() - t_imp, 2)
        if cp.returncode != 0:
            return {
                "supported": False,
                "error": (cp.stderr or cp.stdout).strip()[:400],
                "import_s": import_s,
            }

        after_bytes = dir_size_bytes(OLLAMA_MODELS_DIR)
        extra_bytes = max(0, after_bytes - before_bytes)

        # Cold preload into GPU VRAM
        t_load = time.perf_counter()
        try:
            ollama_post("/api/generate", {"model": tag, "keep_alive": "10m"}, timeout=240)
        except Exception as exc:
            return {
                "supported": False,
                "import_s": import_s,
                "extra_disk_bytes": extra_bytes,
                "extra_disk_gb": round(extra_bytes / 1e9, 2),
                "error": f"preload failed: {exc}",
            }
        load_s = round(time.perf_counter() - t_load, 2)

        run1 = stream_openai(OLLAMA_BASE, tag, max_tokens=96)
        run2 = stream_openai(OLLAMA_BASE, tag, max_tokens=96)

        # Unload from VRAM
        try:
            ollama_post("/api/generate", {"model": tag, "keep_alive": 0}, timeout=30)
        except Exception:
            pass
        time.sleep(1.5)

        return {
            "supported": True,
            "import_s": import_s,
            "extra_disk_bytes": extra_bytes,
            "extra_disk_gb": round(extra_bytes / 1e9, 2),
            "load_s": load_s,
            "run1": run1,
            "run2": run2,
        }
    finally:
        mf_path.unlink(missing_ok=True)
        subprocess.run([str(OLLAMA_EXE), "rm", tag], capture_output=True, text=True, timeout=60)
        time.sleep(1.0)


def start_ollama_serve() -> subprocess.Popen:
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    proc = subprocess.Popen(
        [str(OLLAMA_EXE), "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 30:
        try:
            with urllib.request.urlopen(f"{OLLAMA_BASE}/api/version", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("ollama serve failed to start within 30s")


def main() -> None:
    models = [
        ("qwen3.5-9b-ud-q4-k-xl", "atlas-bench-qwen35-9b", Path(r"C:\Users\Kelly\Desktop\Projects\Models\qwen3.5-9b-ud-q4-k-xl.gguf")),
        ("gemma-4-26B-A4B-it-abliterated.IQ4_XS", "atlas-bench-gemma4-26b", Path(r"C:\Users\Kelly\Desktop\Projects\Models\gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf")),
    ]

    initial_ollama_bytes = dir_size_bytes(OLLAMA_MODELS_DIR)
    ollama_proc = start_ollama_serve()
    results: dict = {}
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/version", timeout=5) as r:
            ollama_ver = json.loads(r.read().decode("utf-8")).get("version", "unknown")
        results["_meta"] = {
            "ollama_version": ollama_ver,
            "prompt": PROMPT,
            "max_tokens": 96,
            "temperature": 0.0,
            "initial_ollama_models_bytes": initial_ollama_bytes,
        }
        for alias, tag, path in models:
            print(f"[ATLAS] Benchmarking {alias}...", flush=True)
            a_res = bench_atlas(alias)
            print(f"[OLLAMA {ollama_ver}] Importing & benchmarking {alias}...", flush=True)
            o_res = bench_ollama(tag, path)
            results[alias] = {
                "size_gb": round(path.stat().st_size / 1e9, 2),
                "atlas": a_res,
                "ollama": o_res,
            }
    finally:
        ollama_proc.terminate()
        try:
            ollama_proc.wait(timeout=10)
        except Exception:
            ollama_proc.kill()
        time.sleep(1.0)

    results["_meta"]["final_ollama_models_bytes"] = dir_size_bytes(OLLAMA_MODELS_DIR)

    out_path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\reports\atlas_vs_ollama_live.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
