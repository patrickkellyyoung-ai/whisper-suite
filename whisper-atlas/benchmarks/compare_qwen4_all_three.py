"""Reproducible 3-way benchmark on Qwen4-35B-A3B-Heretic-IQ4_XS.gguf (33.58 GB):
  1. Whisper ATLAS (zero-copy)
  2. Raw llama.cpp (bundled b13004, --fit + --cpu-moe)
  3. Ollama 0.40.16 (temporary import, timed & measured, then fully cleaned up)
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ATLAS_BASE = "http://127.0.0.1:11435"
LLAMA_BIN = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\bin\llama-server.exe")
OLLAMA_EXE = Path(r"C:\Users\Kelly\AppData\Local\Programs\Ollama\ollama.exe")
OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_MODELS_DIR = Path.home() / ".ollama" / "models"
MODEL_ALIAS = "Qwen4-35B-A3B-Heretic-IQ4_XS"
MODEL_PATH = Path(r"C:\Users\Kelly\Desktop\Projects\Models\Qwen4-35B-A3B-Heretic-IQ4_XS.gguf")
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
    with urllib.request.urlopen(req, timeout=300) as resp:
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
        urllib.request.urlopen(req, timeout=20).read()
    except Exception:
        pass
    time.sleep(1.5)


def bench_atlas() -> dict:
    atlas_unload(MODEL_ALIAS)
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"{ATLAS_BASE}/v1/atlas/models/{MODEL_ALIAS}/load",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            load_info = json.loads(r.read().decode("utf-8"))
        load_s = round(time.perf_counter() - t0, 2)
        run1 = stream_openai(ATLAS_BASE, MODEL_ALIAS, max_tokens=96)
        run2 = stream_openai(ATLAS_BASE, MODEL_ALIAS, max_tokens=96)
        return {
            "supported": True,
            "import_s": 0.0,
            "extra_disk_bytes": 0,
            "extra_disk_gb": 0.0,
            "load_s": load_s,
            "load_info": load_info,
            "run1": run1,
            "run2": run2,
        }
    except Exception as exc:
        return {"supported": False, "error": str(exc)[:400]}
    finally:
        atlas_unload(MODEL_ALIAS)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def bench_raw_llamacpp() -> dict:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        str(LLAMA_BIN),
        "-m", str(MODEL_PATH),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "4096",
        "-fa", "on",
        "--split-mode", "layer",
        "--fit", "on",
        "--fit-target", "1351,860",
        "--cpu-moe",
        "--jinja",
        "--no-webui",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(LLAMA_BIN.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        while time.perf_counter() - t0 < 240:
            if proc.poll() is not None:
                err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", "replace")
                return {"supported": False, "error": err[-400:].strip()}
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.3)
        if not ready:
            return {"supported": False, "error": "timed out waiting for llama-server /health"}
        load_s = round(time.perf_counter() - t0, 2)
        run1 = stream_openai(base, MODEL_PATH.stem, max_tokens=96)
        run2 = stream_openai(base, MODEL_PATH.stem, max_tokens=96)
        return {
            "supported": True,
            "import_s": 0.0,
            "extra_disk_bytes": 0,
            "extra_disk_gb": 0.0,
            "load_s": load_s,
            "run1": run1,
            "run2": run2,
        }
    except Exception as exc:
        return {"supported": False, "error": str(exc)[:400]}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
        time.sleep(2.0)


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


def ollama_post(endpoint: str, body: dict, timeout: int = 300) -> dict:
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


def bench_ollama() -> dict:
    tag = "atlas-bench-qwen4-35b"
    proc = start_ollama_serve()
    mf_path = None
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/version", timeout=5) as r:
            ollama_ver = json.loads(r.read().decode("utf-8")).get("version", "unknown")

        before_bytes = dir_size_bytes(OLLAMA_MODELS_DIR)
        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as tf:
            tf.write(f"FROM {MODEL_PATH}\nPARAMETER num_ctx 4096\n")
            mf_path = Path(tf.name)

        t_imp = time.perf_counter()
        cp = subprocess.run(
            [str(OLLAMA_EXE), "create", tag, "-f", str(mf_path)],
            capture_output=True,
            text=True,
            timeout=900,
        )
        import_s = round(time.perf_counter() - t_imp, 2)
        after_bytes = dir_size_bytes(OLLAMA_MODELS_DIR)
        extra_bytes = max(0, after_bytes - before_bytes)

        if cp.returncode != 0:
            return {
                "ollama_version": ollama_ver,
                "supported": False,
                "import_s": import_s,
                "extra_disk_bytes": extra_bytes,
                "extra_disk_gb": round(extra_bytes / 1e9, 2),
                "error": (cp.stderr or cp.stdout).strip()[-400:],
            }

        t_load = time.perf_counter()
        try:
            ollama_post("/api/generate", {"model": tag, "keep_alive": "10m"}, timeout=300)
        except Exception as exc:
            return {
                "ollama_version": ollama_ver,
                "supported": False,
                "import_s": import_s,
                "extra_disk_bytes": extra_bytes,
                "extra_disk_gb": round(extra_bytes / 1e9, 2),
                "error": f"preload failed: {exc}"[:400],
            }
        load_s = round(time.perf_counter() - t_load, 2)

        try:
            run1 = stream_openai(OLLAMA_BASE, tag, max_tokens=96)
            run2 = stream_openai(OLLAMA_BASE, tag, max_tokens=96)
        except Exception as exc:
            return {
                "ollama_version": ollama_ver,
                "supported": False,
                "import_s": import_s,
                "extra_disk_bytes": extra_bytes,
                "extra_disk_gb": round(extra_bytes / 1e9, 2),
                "load_s": load_s,
                "error": f"inference failed: {exc}"[:400],
            }

        try:
            ollama_post("/api/generate", {"model": tag, "keep_alive": 0}, timeout=30)
        except Exception:
            pass
        time.sleep(1.5)

        return {
            "ollama_version": ollama_ver,
            "supported": True,
            "import_s": import_s,
            "extra_disk_bytes": extra_bytes,
            "extra_disk_gb": round(extra_bytes / 1e9, 2),
            "load_s": load_s,
            "run1": run1,
            "run2": run2,
        }
    finally:
        if mf_path is not None:
            mf_path.unlink(missing_ok=True)
        try:
            subprocess.run([str(OLLAMA_EXE), "rm", tag], capture_output=True, text=True, timeout=60)
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        time.sleep(1.5)
        # Scrub any orphaned blobs left behind by Ollama on Windows
        blobs_dir = OLLAMA_MODELS_DIR / "blobs"
        if blobs_dir.exists():
            for p in blobs_dir.iterdir():
                if p.is_file():
                    try:
                        p.unlink()
                    except OSError:
                        pass


def main() -> None:
    print(f"[1/3] Whisper ATLAS on {MODEL_ALIAS} ({MODEL_PATH.stat().st_size / 1e9:.2f} GB)...", flush=True)
    atlas_res = bench_atlas()
    print(f"[2/3] Raw llama.cpp on {MODEL_ALIAS}...", flush=True)
    llama_res = bench_raw_llamacpp()
    print(f"[3/3] Ollama on {MODEL_ALIAS}...", flush=True)
    ollama_res = bench_ollama()

    out = {
        "model": MODEL_PATH.name,
        "size_gb": round(MODEL_PATH.stat().st_size / 1e9, 2),
        "prompt": PROMPT,
        "max_tokens": 96,
        "temperature": 0.0,
        "atlas": atlas_res,
        "llamacpp": llama_res,
        "ollama": ollama_res,
        "final_ollama_models_bytes": dir_size_bytes(OLLAMA_MODELS_DIR),
    }
    out_path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\reports\qwen4_all_three.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
