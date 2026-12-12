"""Universal zero-copy model discovery across Ollama, LM Studio, HuggingFace Hub, and local folders.

Zero hardcoded usernames or machine-specific paths: derives every default root from
``Path.home()`` and environment variables (``ATLAS_MODELS_DIR``, ``OLLAMA_MODELS``,
``HF_HOME``).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atlas.discovery import scan_roots


@dataclass
class UniversalDiscovered:
    path: str
    alias: str
    format: str
    size_bytes: int
    source: str  # "ollama" | "lmstudio" | "huggingface" | "local"


def default_model_roots() -> list[dict[str, str]]:
    """Return existing standard model directories on the current user's machine."""
    home = Path.home()
    candidates: list[tuple[str, Path]] = []

    env_dir = os.environ.get("ATLAS_MODELS_DIR")
    if env_dir:
        candidates.append(("custom", Path(env_dir)))

    ollama_env = os.environ.get("OLLAMA_MODELS")
    candidates.append(("ollama", Path(ollama_env) if ollama_env else home / ".ollama" / "models"))
    candidates.append(("lmstudio", home / ".lmstudio" / "models"))
    candidates.append(("lmstudio", home / ".cache" / "lm-studio" / "models"))

    hf_home = os.environ.get("HF_HOME")
    candidates.append(("huggingface", (Path(hf_home) / "hub") if hf_home else home / ".cache" / "huggingface" / "hub"))

    for local_sub in (
        home / "Models",
        home / "models",
        home / "Desktop" / "Models",
        home / "Desktop" / "Projects" / "Models",
    ):
        candidates.append(("local", local_sub))

    seen: set[str] = set()
    found: list[dict[str, str]] = []
    for source, path in candidates:
        try:
            resolved = str(path.resolve())
        except OSError:
            continue
        if resolved in seen or not path.exists():
            continue
        seen.add(resolved)
        found.append({"source": source, "path": resolved})
    return found


def discover_ollama_models(ollama_root: Path | None = None) -> list[UniversalDiscovered]:
    """Parse Ollama manifests and resolve each model to its raw GGUF blob (zero-copy)."""
    root = ollama_root or (Path(os.environ["OLLAMA_MODELS"]) if os.environ.get("OLLAMA_MODELS") else Path.home() / ".ollama" / "models")
    manifests_dir = root / "manifests"
    blobs_dir = root / "blobs"
    if not manifests_dir.is_dir() or not blobs_dir.is_dir():
        return []

    results: list[UniversalDiscovered] = []
    for mf in manifests_dir.rglob("*"):
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        layers = data.get("layers") or []
        model_layer = next(
            (l for l in layers if l.get("mediaType") == "application/vnd.ollama.image.model"),
            None,
        )
        if not model_layer or not model_layer.get("digest"):
            continue
        digest = str(model_layer["digest"]).replace(":", "-")
        blob = blobs_dir / digest
        if not blob.is_file():
            continue
        # Verify GGUF magic bytes without reading the file
        try:
            with open(blob, "rb") as f:
                if f.read(4) != b"GGUF":
                    continue
        except OSError:
            continue
        rel_parts = mf.relative_to(manifests_dir).parts
        # e.g. registry.ollama.ai / library / llama3.2 / latest -> llama3.2:latest
        if len(rel_parts) >= 2:
            alias = f"ollama/{rel_parts[-2]}:{rel_parts[-1]}"
        else:
            alias = f"ollama/{mf.name}"
        results.append(UniversalDiscovered(
            path=str(blob.resolve()),
            alias=alias,
            format="gguf",
            size_bytes=blob.stat().st_size,
            source="ollama",
        ))
    return results


def discover_all_ecosystems(max_depth: int = 4) -> list[dict[str, Any]]:
    """Auto-discover models across Ollama, LM Studio, HuggingFace Hub, and local folders."""
    out: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    # 1. Ollama zero-copy GGUF blobs
    for item in discover_ollama_models():
        if item.path not in seen_paths:
            seen_paths.add(item.path)
            out.append({
                "path": item.path,
                "alias": item.alias,
                "format": item.format,
                "size_bytes": item.size_bytes,
                "source": item.source,
            })

    # 2. LM Studio, HuggingFace Hub, and local model directories
    for entry in default_model_roots():
        src = entry["source"]
        if src == "ollama":
            continue
        root = Path(entry["path"])
        try:
            found = scan_roots([root], max_depth=max_depth)
        except Exception:
            continue
        for m in found:
            resolved = str(Path(m.path).resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            alias = Path(resolved).stem if Path(resolved).is_file() else Path(resolved).name
            out.append({
                "path": resolved,
                "alias": alias,
                "format": m.format,
                "size_bytes": m.size_bytes,
                "source": src,
            })
    return out
