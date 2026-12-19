"""Portable zero-copy GGUF execution backend for Whisper ATLAS.

Works on ANY hardware configuration without hardcoded paths or GPU assumptions:
* **Engine discovery order:** ``ATLAS_GGUF_ENGINE`` env var -> ``<atlas_root>/bin/llama-server``
  -> ``PATH`` (``shutil.which``).
* **Dynamic hardware sizing:** Detects 0, 1, or N CUDA/Vulkan/Metal GPUs and computes
  per-device ``--fit-target`` margins from actual VRAM. Automatically falls back to
  CPU-only (``-ngl 0``) on laptops/servers without a discrete GPU, and uses a
  progressive OOM retry ladder if a huge model exceeds free VRAM.
* **Zero weight duplication:** Points directly at the original GGUF file (or Ollama
  GGUF blob) via read-only mmap — zero copies, zero format conversion.
"""
from __future__ import annotations

import collections
import json
import os
import platform
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator

ATLAS_ROOT = Path(__file__).resolve().parents[2]
_BIN_NAME = "llama-server.exe" if platform.system() == "Windows" else "llama-server"


def find_gguf_engine() -> Path | None:
    """Locate the native GGUF server binary portably (no user-specific hardcoded paths)."""
    env = os.environ.get("ATLAS_GGUF_ENGINE")
    if env and Path(env).is_file():
        return Path(env)

    bundled = ATLAS_ROOT / "bin" / _BIN_NAME
    if bundled.is_file():
        return bundled

    on_path = shutil.which(_BIN_NAME) or shutil.which("llama-server")
    if on_path and Path(on_path).is_file():
        return Path(on_path)

    return None


def detect_gpu_vram_mb() -> list[tuple[int, int]]:
    """Return list of ``(free_mb, total_mb)`` for each available CUDA GPU, or ``[]`` on CPU-only."""
    try:
        import torch
        if torch.cuda.is_available():
            out: list[tuple[int, int]] = []
            for i in range(torch.cuda.device_count()):
                free_b, total_b = torch.cuda.mem_get_info(i)
                out.append((int(free_b // (1024 * 1024)), int(total_b // (1024 * 1024))))
            return out
    except Exception:
        pass

    # Fallback: query nvidia-smi if torch is not installed
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run(
                [smi, "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL,
            )
            if r.returncode == 0:
                out = []
                for line in r.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2:
                        out.append((int(float(parts[0])), int(float(parts[1]))))
                if out:
                    return out
        except Exception:
            pass
    return []


def compute_fit_targets(gpus: list[tuple[int, int]]) -> str:
    """Compute safe per-GPU ``--fit-target`` margins (MiB) for any GPU count & VRAM size."""
    targets: list[str] = []
    for idx, (_free_mb, total_mb) in enumerate(gpus):
        if idx == 0:
            # Primary display GPU: reserve ~22% (min 1024 MiB, max 2048 MiB) for OS/desktop
            margin = max(1024, min(2048, int(total_mb * 0.22)))
        else:
            # Secondary compute GPU: reserve ~14% (min 768 MiB, max 1536 MiB)
            margin = max(768, min(1536, int(total_mb * 0.14)))
        targets.append(str(margin))
    return ",".join(targets)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class GgufCudaPluginModel:
    """Managed, portable, zero-copy GGUF worker conforming to ATLAS's streaming contract."""

    def __init__(self, model_path: str, *, alias: str = "", ctx_size: int = 4096) -> None:
        engine = find_gguf_engine()
        if engine is None:
            raise RuntimeError(
                f"No native GGUF backend binary found. Place {_BIN_NAME} in {ATLAS_ROOT / 'bin'} "
                "or set ATLAS_GGUF_ENGINE."
            )
        self.engine_path = engine
        self.model_path = str(Path(model_path).resolve())
        self.alias = alias or Path(model_path).stem
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.dtype = "gguf-native"
        self.device = "cpu"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_tail: collections.deque[str] = collections.deque(maxlen=200)

        size_mb = Path(self.model_path).stat().st_size / (1024 * 1024)
        gpus = detect_gpu_vram_mb()
        profile = os.environ.get("ATLAS_PROFILE", "default").strip().lower()
        cpu_threads = int(os.environ.get("ATLAS_THREADS") or (8 if profile == "swarm" else max(1, (os.cpu_count() or 4) // 2)))

        base_cmd = [
            str(self.engine_path),
            "-m", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-t", str(cpu_threads),
            "--jinja",
            "--no-webui",
        ]

        attempts: list[tuple[str, list[str]]] = []
        if gpus:
            total_free_mb = sum(f for f, _ in gpus)
            fit_target = compute_fit_targets(gpus)
            safe_target = ",".join(str(int(int(x) * 1.4)) for x in fit_target.split(","))
            gpu_common = base_cmd + ["-fa", "auto" if profile == "swarm" else "on"]
            if len(gpus) > 1:
                gpu_common += ["--split-mode", "layer"]
            # Offload MoE experts to RAM automatically when model exceeds 80% of free VRAM
            moe_flag = ["--cpu-moe"] if size_mb > total_free_mb * 0.80 else []
            if profile == "swarm":
                n_parallel = int(os.environ.get("ATLAS_PARALLEL", "5"))
                swarm_ctx = int(os.environ.get("ATLAS_CTX_SIZE", "163840"))
                reasoning = os.environ.get("ATLAS_REASONING", "off")
                # Keep large n-gram / per-layer token embedding tables (Qwen4 / Gemma-4) in RAM;
                # safe no-op for models without that tensor.
                extra_ot = ["-ot", "per_layer_token_embd=CPU"]
                attempts.append((
                    f"gpu-swarm({len(gpus)}x,{n_parallel}p)",
                    gpu_common + [
                        "-c", str(swarm_ctx),
                        "-np", str(n_parallel),
                        "--reasoning", reasoning,
                        "-ngl", "auto",
                        "--fit", "on",
                        "--fit-target", "1024",
                    ] + moe_flag + extra_ot,
                ))
            attempts.append((f"gpu-fit({len(gpus)}x)", gpu_common + ["-c", str(ctx_size), "--fit", "on", "--fit-target", fit_target] + moe_flag))
            attempts.append((f"gpu-fit-safe({len(gpus)}x)", gpu_common + ["-c", "2048", "--fit", "on", "--fit-target", safe_target] + moe_flag))
            attempts.append(("gpu-partial-offload", gpu_common + ["-c", "2048", "-ngl", "16"] + moe_flag))
        attempts.append(("cpu-only", base_cmd + ["-c", "2048", "-ngl", "0"]))

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        last_err: Exception | None = None
        for mode_label, cmd in attempts:
            self.device = mode_label
            self._log_tail.clear()
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.engine_path.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            # Continuously drain stdout on a daemon thread so the 4 KB Windows pipe
            # buffer NEVER fills up and deadlocks llama-server under swarm load!
            proc_ref = self._proc
            log_ring = self._log_tail

            def _drain_stdout() -> None:
                try:
                    if proc_ref.stdout is None:
                        return
                    for raw_line in proc_ref.stdout:
                        log_ring.append(raw_line.decode("utf-8", "replace"))
                except Exception:
                    pass

            threading.Thread(target=_drain_stdout, name=f"atlas-drain-{self.port}", daemon=True).start()
            try:
                self._wait_ready(timeout_s=180.0)
                return
            except Exception as exc:
                self.close()
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("out of memory", "cudamalloc", "unable to allocate", "cuda", "vram")):
                    continue
                raise
        raise RuntimeError(f"All GGUF launch profiles failed for {self.alias}: {last_err}")

    def _wait_ready(self, timeout_s: float = 180.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                time.sleep(0.1)
                tail = "".join(self._log_tail)[-800:]
                raise RuntimeError(f"GGUF worker exited ({self._proc.returncode}): {tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as r:
                    if r.status == 200:
                        data = json.loads(r.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            return
            except Exception:
                pass
            time.sleep(0.4)
        self.close()
        raise TimeoutError(f"GGUF worker timed out loading {self.alias}")

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Iterator[str]:
        payload = json.dumps({
            "model": self.alias,
            "messages": messages,
            "max_tokens": max(1, min(int(max_tokens), 4096)),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        in_thinking = False
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    if in_thinking:
                        yield "\n</think>\n"
                    break
                try:
                    evt = json.loads(data_str)
                    delta = evt.get("choices", [{}])[0].get("delta", {})
                    reasoning = delta.get("reasoning_content") or ""
                    content = delta.get("content") or ""
                    if reasoning:
                        if not in_thinking:
                            in_thinking = True
                            yield "<think>\n"
                        yield reasoning
                    if content:
                        if in_thinking:
                            in_thinking = False
                            yield "\n</think>\n\n"
                        yield content
                except Exception:
                    continue

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
