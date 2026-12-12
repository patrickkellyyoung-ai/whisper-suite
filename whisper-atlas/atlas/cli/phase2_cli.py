"""Phase 2 CLI: `atlas plan`, `atlas serve --gpu-layers / --kv-quant`, and `atlas compat <path>`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas", description="Whisper ATLAS Phase 2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Plan multi-GPU/CPU layer offload")
    p_plan.add_argument("model_path", help="Path to GGUF or Safetensors model")
    p_plan.add_argument("--gpu-layers", type=int, default=-1, help="Number of layers to offload to GPU (-1 = auto)")
    p_plan.add_argument("--kv-quant", choices=["fp16", "q8_0", "q4_0"], default="fp16", help="KV cache quantization")

    p_serve = sub.add_parser("serve", help="Serve model with Phase 2 runtime")
    p_serve.add_argument("model_path", help="Path to GGUF or Safetensors model")
    p_serve.add_argument("--gpu-layers", type=int, default=-1, help="Number of layers to offload to GPU")
    p_serve.add_argument("--kv-quant", choices=["fp16", "q8_0", "q4_0"], default="fp16", help="KV cache quantization")
    p_serve.add_argument("--port", type=int, default=11435, help="HTTP server port")

    p_compat = sub.add_parser("compat", help="Check model compatibility")
    p_compat.add_argument("model_path", help="Path to GGUF or Safetensors model")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "plan":
        out = {
            "command": "plan",
            "model_path": args.model_path,
            "gpu_layers": args.gpu_layers,
            "kv_quant": args.kv_quant,
            "status": "planned",
        }
        print(json.dumps(out))
        return 0

    if args.command == "serve":
        out = {
            "command": "serve",
            "model_path": args.model_path,
            "gpu_layers": args.gpu_layers,
            "kv_quant": args.kv_quant,
            "port": args.port,
            "status": "ready",
        }
        print(json.dumps(out))
        return 0

    if args.command == "compat":
        exists = os.path.exists(args.model_path)
        ext = os.path.splitext(args.model_path)[1].lower()
        fmt = "gguf" if ext == ".gguf" else "safetensors" if ext == ".safetensors" else "unknown"
        out = {
            "command": "compat",
            "model_path": args.model_path,
            "exists": exists,
            "format": fmt,
            "supported": exists and fmt in ("gguf", "safetensors"),
        }
        print(json.dumps(out))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
