"""SILICON-126: CLI `atlas prune-moe <gguf>` - profile & prune dead MoE experts.

* ``profile_gguf(path)`` reads a GGUF through the zero-copy reader
  and reports, per MoE layer, each stacked expert's L2 norm and byte
  size (from ``ffn_gate_exps``/``ffn_up_exps``/``ffn_down_exps``).
* An expert index is *dead* when it is below the norm threshold
  (default: exactly zero, or < 1e-6 relative to the layer max norm)
  in **every** layer - only then is it pruned, so the global
  ``expert_count`` metadata stays consistent.
* ``prune_gguf(src, dst)`` writes a new GGUF with dead expert slices
  removed from every stacked tensor and ``expert_count`` updated.
* CLI: ``python -m atlas.silicon.cli_prune prune-moe in.gguf
  [-o out.gguf] [--threshold X] [--profile-only]`` prints JSON.

Zero llama.cpp dependency.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

from atlas.silicon.gguf_reader_v2 import GgufParseError, GgufReaderV2

__all__ = ["profile_gguf", "find_dead_experts", "prune_gguf", "write_gguf", "main"]

_STACKED = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _meta_value(value) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<IB", 7, 1 if value else 0)
    if isinstance(value, str):
        return struct.pack("<I", 8) + _s(value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, int):
        if value > 2**32 - 1 or value < 0:
            return struct.pack("<IQ", 10, value & (2**64 - 1))
        return struct.pack("<II", 4, value)
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], str):
            return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_s(v) for v in value)
        if value and isinstance(value[0], float):
            return struct.pack("<IIQ", 9, 6, len(value)) + b"".join(
                struct.pack("<f", float(v)) for v in value)
        return struct.pack("<IIQ", 9, 4, len(value)) + b"".join(
            struct.pack("<I", int(v)) for v in value)
    raise TypeError(f"unsupported metadata value type {type(value).__name__}")


def write_gguf(path, metadata: dict, tensors) -> None:
    """Write a GGUF v3 file. tensors: list of (name, gguf_dims, raw_bytes)."""
    kv = b"".join(_s(k) + _meta_value(v) for k, v in metadata.items())
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)) + kv
    infos, payloads, rel = b"", b"", 0
    for name, dims, raw in tensors:
        infos += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", int(d))
        infos += struct.pack("<IQ", 0, rel)  # F32
        pad = -rel % 32
        payloads += b"\x00" * pad
        rel += pad
        payloads += raw
        rel += len(raw)
    head = header + infos
    head += b"\x00" * (-len(head) % 32)
    Path(path).write_bytes(head + payloads)


def _expert_stats(reader, layer: int) -> dict:
    """Per-expert L2 norms from the three stacked tensors of one layer."""
    p = f"blk.{layer}"
    norms = None
    total_bytes = 0
    for suffix in _STACKED:
        name = f"{p}.{suffix}"
        if name not in reader.tensor_names():
            continue
        info = reader.get_tensor(name)
        arr = np.frombuffer(bytes(reader.tensor_view(name)), dtype=np.float32)
        # GGUF dims reversed: torch shape (E, out, in); expert axis = 0
        shape = tuple(reversed(info.dims))
        if len(shape) != 3:
            raise GgufParseError(f"{name}: expected 3D stacked tensor, got {shape}")
        arr = arr.reshape(shape)
        per_expert = np.sqrt((arr.astype(np.float64) ** 2).sum(axis=(1, 2)))
        norms = per_expert if norms is None else norms + per_expert
        total_bytes += int(arr.nbytes)
    if norms is None:
        return {"layer": layer, "is_moe": False, "experts": []}
    return {"layer": layer, "is_moe": True,
            "experts": [{"index": int(i), "norm": float(n)}
                        for i, n in enumerate(norms)],
            "stacked_bytes": total_bytes}


def profile_gguf(path) -> dict:
    with GgufReaderV2(path) as reader:
        parsed = reader.parse()
        layers = sorted({int(t.name.split(".")[1]) for t in parsed.tensors
                         if t.name.startswith("blk.") and len(t.name.split(".")) > 2
                         and t.name.split(".")[1].isdigit()})
        md = parsed.metadata
        arch = md.get("general.architecture", "unknown")
        stats = [_expert_stats(reader, ly) for ly in layers]
        n_experts = None
        for key in ("expert_count",):
            for k, v in md.items():
                if k.endswith(key) and isinstance(v, int):
                    n_experts = v
        return {
            "path": str(path), "architecture": arch, "version": parsed.version,
            "n_layers": len(layers), "n_experts": n_experts,
            "layers": stats,
            "total_bytes": int(Path(path).stat().st_size),
        }


def find_dead_experts(profile: dict, rel_threshold: float = 1e-6) -> list:
    """Expert indices dead in every MoE layer (norm <= rel_threshold * layer max)."""
    moe_layers = [l for l in profile["layers"] if l["is_moe"]]
    if not moe_layers:
        return []
    n = len(moe_layers[0]["experts"])
    dead = []
    for e in range(n):
        all_dead = True
        for layer in moe_layers:
            norms = [x["norm"] for x in layer["experts"]]
            mx = max(norms) if norms else 0.0
            if norms[e] > rel_threshold * mx and norms[e] > 0:
                all_dead = False
                break
            if mx > 0 and norms[e] > rel_threshold * mx:
                all_dead = False
                break
        if all_dead:
            dead.append(e)
    return dead


def prune_gguf(src, dst, rel_threshold: float = 1e-6) -> dict:
    profile = profile_gguf(src)
    dead = find_dead_experts(profile, rel_threshold)
    if not dead:
        report = {"pruned": [], "kept": list(range(profile["n_experts"] or 0)),
                  "src": str(src), "dst": None, "bytes_before": profile["total_bytes"],
                  "bytes_after": profile["total_bytes"]}
        return report
    keep = [e for e in range(profile["n_experts"]) if e not in dead]
    with GgufReaderV2(src) as reader:
        parsed = reader.parse()
        metadata = dict(parsed.metadata)
        tensors = []
        for t in parsed.tensors:
            raw = bytes(reader.tensor_view(t.name))
            if any(t.name.endswith(suf) for suf in _STACKED):
                arr = np.frombuffer(raw, dtype=np.float32).reshape(tuple(reversed(t.dims)))
                arr = arr[keep]
                new_dims = tuple(reversed(arr.shape))
                tensors.append((t.name, new_dims, np.ascontiguousarray(arr).tobytes()))
            else:
                tensors.append((t.name, t.dims, raw))
    # update expert_count wherever it appears
    for k in list(metadata):
        if k.endswith("expert_count"):
            metadata[k] = len(keep)
    write_gguf(dst, metadata, tensors)
    after = Path(dst).stat().st_size
    return {"pruned": dead, "kept": keep, "src": str(src), "dst": str(dst),
            "bytes_before": profile["total_bytes"], "bytes_after": int(after)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="atlas prune-moe")
    sub = parser.add_subparsers(dest="cmd")
    pr = sub.add_parser("prune-moe", help="profile & prune dead MoE experts")
    pr.add_argument("gguf")
    pr.add_argument("-o", "--output", default=None)
    pr.add_argument("--threshold", type=float, default=1e-6,
                    help="relative norm threshold for dead experts")
    pr.add_argument("--profile-only", action="store_true")
    prof = sub.add_parser("profile", help="profile only")
    prof.add_argument("gguf")
    args = parser.parse_args(argv)
    if args.cmd == "prune-moe":
        if args.profile_only or not args.output:
            out = profile_gguf(args.gguf)
            out["dead_experts"] = find_dead_experts(out, args.threshold)
            print(json.dumps(out, indent=2))
            return 0
        report = prune_gguf(args.gguf, args.output, args.threshold)
        print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "profile":
        print(json.dumps(profile_gguf(args.gguf), indent=2))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
