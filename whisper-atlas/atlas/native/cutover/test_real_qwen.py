"""ATLAS3-166: Real-model Qwen 3.5 / Qwen 4 GGUF end-to-end native smoke test.

Exercises the actual Qwen GGUF checkpoints on disk through ATLAS's native
zero-wrapper stack (no llama.cpp, no llama-server, no subprocess inference):

* Qwen 3.5 9B (``qwen35`` hybrid SSM + full-attention, UD-Q4_K_XL) —
  zero-copy header parse, hybrid layer-layout validation (SSM layers vs
  full-attention layers every ``full_attention_interval``), real Q4_K weight
  rows decoded through the native K-quant path and cross-checked against the
  standalone ``q4k_unpack`` reference, plus a live CUDA RMSNorm kernel run
  with the model's real ``blk.0.attn_norm.weight``.
* Qwen 4 35B-A3B pruned (``qwen4exp`` MoE, IQ4_XS) —
  header/prune metadata validation and a real MoE layer forward through
  ``QwenMoeGgufRunner`` (mmap expert slices, IQ4_XS dequant, NVRTC top-k
  routing kernel on CUDA, lazy expert residency), checking numerical sanity,
  determinism, cache bounds, and no mutation of the source GGUF.

Model paths default to ``C:/Users/Kelly/Desktop/Projects/Models`` and can be
overridden with ``ATLAS_QWEN35_GGUF`` / ``ATLAS_QWEN4_GGUF``.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]          # .../whisper_atlas
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.errors import InvalidModelError  # noqa: E402
from atlas.moe.expert_ffn import dequantize_rows  # noqa: E402
from atlas.native.gguf.mmap_header import parse_header  # noqa: E402
from atlas.native.gguf.q4k_unpack import unpack_q4k  # noqa: E402
from atlas.native.runtime.cuda_rmsnorm import rmsnorm_residual_cuda  # noqa: E402
from atlas.silicon.models.qwen_moe_runner import QwenMoeGgufRunner  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

MODELS_DIR = Path(r"C:\Users\Kelly\Desktop\Projects\Models")
TOKEN = "ATLAS3-166-R2_OK"


class QwenSmokeError(RuntimeError):
    """Missing or malformed Qwen checkpoint for the smoke test."""


# ------------------------------------------------------------ discovery ------
def _models_dir() -> Path:
    override = os.environ.get("ATLAS_QWEN_MODELS_DIR")
    return Path(override) if override else MODELS_DIR


def discover_qwen35() -> Path:
    env = os.environ.get("ATLAS_QWEN35_GGUF")
    if env:
        p = Path(env)
        if not p.is_file():
            raise QwenSmokeError(f"ATLAS_QWEN35_GGUF points to missing file: {p}")
        return p
    root = _models_dir()
    if not root.is_dir():
        raise QwenSmokeError(f"Qwen models directory missing: {root}")
    candidates = sorted(root.glob("*.gguf"))
    preferred = [p for p in candidates if "qwen3.5" in p.name.lower()]
    fallback = [p for p in candidates if "qwen" in p.name.lower()]
    for p in preferred + fallback:
        if p.stat().st_size < 1024:
            continue
        try:
            header = parse_header(p)
        except Exception:  # noqa: BLE001 - skip unreadable unrelated file
            continue
        if str(header.metadata.raw.get("general.architecture", "")) == "qwen35":
            return p
    raise QwenSmokeError("no Qwen 3.5 (arch=qwen35) GGUF found in Models")


def discover_qwen4() -> Path:
    env = os.environ.get("ATLAS_QWEN4_GGUF")
    if env:
        p = Path(env)
        if not p.is_file():
            raise QwenSmokeError(f"ATLAS_QWEN4_GGUF points to missing file: {p}")
        return p
    root = _models_dir()
    if not root.is_dir():
        raise QwenSmokeError(f"Qwen models directory missing: {root}")
    candidates = sorted(root.glob("*.gguf"))
    # Prefer the pruned Qwen4 checkpoint (fast to decode, real MoE layer).
    preferred = [p for p in candidates
                 if "qwen4" in p.name.lower() and "pruned" in p.name.lower()]
    other = [p for p in candidates if "qwen4" in p.name.lower()]
    for p in preferred + other:
        if p.stat().st_size < 1024:
            continue
        try:
            header = parse_header(p)
        except Exception:  # noqa: BLE001
            continue
        if str(header.metadata.raw.get("general.architecture", "")) == "qwen4exp":
            return p
    raise QwenSmokeError("no Qwen 4 (arch=qwen4exp) GGUF found in Models")


# ----------------------------------------------------------- Qwen 3.5 ---------
def inspect_qwen35(path: Path) -> dict[str, Any]:
    """Validate the real Qwen 3.5 GGUF header, hybrid layout and tensor bounds."""
    header = parse_header(path)
    meta = header.metadata.raw
    arch = str(meta.get("general.architecture") or "")
    if arch != "qwen35":
        raise QwenSmokeError(f"expected arch qwen35, got {arch!r}")
    required = [
        "block_count", "embedding_length", "feed_forward_length",
        "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.value_length",
        "attention.layer_norm_rms_epsilon", "full_attention_interval",
        "rope.freq_base", "ssm.conv_kernel", "ssm.state_size",
        "ssm.group_count", "ssm.inner_size", "ssm.time_step_rank",
    ]
    missing = [k for k in required if f"{arch}.{k}" not in meta]
    if missing:
        raise QwenSmokeError(f"Qwen3.5 metadata missing keys: {missing}")
    blocks = int(meta[f"{arch}.block_count"])
    hidden = int(meta[f"{arch}.embedding_length"])
    interval = int(meta[f"{arch}.full_attention_interval"])

    src = GgufTensorSource(path, packed_quants=True)
    try:
        infos = {item.name: item for item in src.list_tensors()}
        names = set(infos)
        size = path.stat().st_size
        if "token_embd.weight" not in infos or "output.weight" not in infos:
            raise QwenSmokeError("missing token_embd.weight or output.weight")
        embed_in, embed_out = map(int, infos["token_embd.weight"].shape)
        if embed_in != hidden:
            raise QwenSmokeError(
                f"embedding width {embed_in} != metadata hidden {hidden}")
        vocab = int(meta.get("tokenizer.ggml.tokens", []) and
                    len(meta["tokenizer.ggml.tokens"]) or 0)
        # tensor_embd is stored ne0=hidden, ne1=vocab in GGUF descriptors.
        shape_pair = tuple(int(x) for x in infos["token_embd.weight"].shape)
        declared_vocab = max(shape_pair)
        if vocab and declared_vocab != vocab:
            raise QwenSmokeError(
                f"token_embd vocab {declared_vocab} != tokenizer vocab {vocab}")

        # Bounds: every tensor byte range must lie inside the file.
        for item in src.list_tensors():
            start, end = src.tensor_byte_range(item.name)
            if start < 0 or end < start or end > size:
                raise QwenSmokeError(
                    f"tensor {item.name} range [{start},{end}) outside file {size}")

        # Hybrid layout: full-attention layers every `interval` layers, the
        # rest are SSM/Mamba-style layers with attn_qkv + ssm_* tensors.
        attn_layers: list[int] = []
        ssm_layers: list[int] = []
        for layer in range(blocks):
            prefix = f"blk.{layer}."
            layer_names = {n[len(prefix):] for n in names if n.startswith(prefix)}
            if not layer_names:
                raise QwenSmokeError(f"layer {layer} has no tensors")
            for common in ("attn_norm.weight", "post_attention_norm.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
                if common not in layer_names:
                    raise QwenSmokeError(f"layer {layer} missing {common}")
            if (layer + 1) % interval == 0:
                for need in ("attn_q.weight", "attn_k.weight", "attn_v.weight",
                             "attn_output.weight", "attn_q_norm.weight",
                             "attn_k_norm.weight"):
                    if need not in layer_names:
                        raise QwenSmokeError(f"attention layer {layer} missing {need}")
                if "ssm_out.weight" in layer_names:
                    raise QwenSmokeError(
                        f"attention layer {layer} unexpectedly has ssm_out.weight")
                attn_layers.append(layer)
            else:
                for need in ("attn_qkv.weight", "ssm_a", "ssm_conv1d.weight",
                             "ssm_alpha.weight", "ssm_beta.weight",
                             "ssm_norm.weight", "ssm_out.weight"):
                    if need not in layer_names:
                        raise QwenSmokeError(f"SSM layer {layer} missing {need}")
                ssm_layers.append(layer)
        if not attn_layers or not ssm_layers:
            raise QwenSmokeError("hybrid layout produced no attention/SSM layers")
    finally:
        src.close()

    return {
        "path": str(path),
        "name": str(meta.get("general.name", "")),
        "version": int(header.version),
        "tensors": int(header.tensor_count),
        "kv": int(header.kv_count),
        "blocks": blocks,
        "hidden": hidden,
        "vocab": vocab,
        "full_attention_interval": interval,
        "attention_layers": len(attn_layers),
        "ssm_layers": len(ssm_layers),
        "first_attention_layer": attn_layers[0],
        "dtype_embed": str(infos["token_embd.weight"].dtype),
        "dtype_output": str(infos["output.weight"].dtype),
        "bytes": int(path.stat().st_size),
    }


def qwen35_real_weight_decode(path: Path) -> dict[str, Any]:
    """Decode real Q4_K rows from Qwen3.5 and cross-check native unpackers."""
    src = GgufTensorSource(path, packed_quants=True)
    try:
        infos = {item.name: item for item in src.list_tensors()}
        info = infos["blk.0.ffn_gate.weight"]
        desc = src.quantization_descriptor("blk.0.ffn_gate.weight")
        if desc["dtype"] != "Q4_K":
            raise QwenSmokeError(f"expected Q4_K gate weights, got {desc['dtype']}")
        # GGUF dims are (ne0=in_features, ne1=out_features) for this tensor.
        in_features = int(info.shape[0])
        n_blocks_per_row = in_features // 256
        view = src.read_tensor_view("blk.0.ffn_gate.weight")
        raw = bytes(view[: 144 * n_blocks_per_row * 3])  # 3 rows worth of bytes
        del view
        rows = dequantize_rows(np.frombuffer(raw, dtype=np.uint8), desc["ggml_type"],
                               in_features, 0, 3)
        if rows.shape != (3, in_features):
            raise QwenSmokeError(f"unexpected decoded shape {rows.shape}")
        if not np.isfinite(rows).all():
            raise QwenSmokeError("decoded Q4_K rows contain non-finite values")
        first_block = unpack_q4k(raw[:144], 1).reshape(-1)
        max_diff = float(np.abs(first_block[:256] - rows[0, :256]).max())
        if max_diff > 1e-6:
            raise QwenSmokeError(
                f"q4k_unpack disagrees with native K-quant decode: {max_diff}")
        return {
            "in_features": in_features,
            "decoded_shape": list(rows.shape),
            "max_abs": float(np.abs(rows).max()),
            "mean_abs": float(np.abs(rows).mean()),
            "parity_max_diff": max_diff,
        }
    finally:
        src.close()


def qwen35_real_cuda_rmsnorm(path: Path) -> dict[str, Any]:
    """Run the live CUDA RMSNorm kernel with Qwen3.5's real attn_norm weight."""
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "CUDA unavailable"}
    src = GgufTensorSource(path, packed_quants=True)
    try:
        weight = np.array(src.dequantize_tensor("blk.0.attn_norm.weight"),
                          dtype=np.float32, copy=True)
    finally:
        src.close()
    if weight.shape != (4096,) or not np.isfinite(weight).all():
        raise QwenSmokeError(f"unexpected attn_norm weight {weight.shape}")
    gen = torch.Generator(device="cpu").manual_seed(166)
    x = torch.randn(2, 4096, generator=gen, dtype=torch.float32)
    residual = torch.zeros_like(x)
    dev = torch.device("cuda:0")
    y, r = rmsnorm_residual_cuda(
        x.to(dev), residual.to(dev), torch.from_numpy(weight).to(dev), eps=1e-6)
    y_host = y.detach().cpu().numpy()
    # float64 oracle
    xv = x.numpy().astype(np.float64)
    rv = residual.numpy().astype(np.float64) + xv
    ms = (rv * rv).mean(axis=-1, keepdims=True)
    expected = rv / np.sqrt(ms + 1e-6) * weight.astype(np.float64)
    max_diff = float(np.abs(y_host - expected).max())
    if not np.allclose(y_host, expected, atol=1e-3, rtol=1e-3):
        raise QwenSmokeError(f"CUDA RMSNorm mismatch: {max_diff}")
    return {
        "shape": list(y_host.shape),
        "weight_norm": float(np.linalg.norm(weight)),
        "max_diff": max_diff,
        "finite": bool(np.isfinite(y_host).all()),
    }


# ------------------------------------------------------------- Qwen 4 --------
def inspect_qwen4(path: Path) -> dict[str, Any]:
    """Validate the real Qwen 4 MoE GGUF header, prune metadata and bounds."""
    header = parse_header(path)
    meta = header.metadata.raw
    arch = str(meta.get("general.architecture") or "")
    if arch != "qwen4exp":
        raise QwenSmokeError(f"expected arch qwen4exp, got {arch!r}")
    required = [
        "block_count", "embedding_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length",
        "attention.value_length", "attention.layer_norm_rms_epsilon",
        "expert_count", "expert_used_count", "expert_feed_forward_length",
        "expert_shared_feed_forward_length", "full_attention_interval",
        "rope.freq_base", "ssm.conv_kernel", "ssm.state_size",
    ]
    missing = [k for k in required if f"{arch}.{k}" not in meta]
    if missing:
        raise QwenSmokeError(f"Qwen4 metadata missing keys: {missing}")
    blocks = int(meta[f"{arch}.block_count"])
    experts = int(meta[f"{arch}.expert_count"])
    used = int(meta[f"{arch}.expert_used_count"])
    hidden = int(meta[f"{arch}.embedding_length"])
    width = int(meta[f"{arch}.expert_feed_forward_length"])

    src = GgufTensorSource(path, packed_quants=True)
    try:
        infos = {item.name: item for item in src.list_tensors()}
        size = path.stat().st_size
        embed = infos.get("token_embd.weight")
        if embed is None or "output.weight" not in infos:
            raise QwenSmokeError("missing token_embd.weight or output.weight")
        if int(embed.shape[0]) != hidden:
            raise QwenSmokeError(
                f"token_embd width {embed.shape[0]} != hidden {hidden}")
        if str(embed.dtype) != "IQ4_XS":
            raise QwenSmokeError(f"expected IQ4_XS embeddings, got {embed.dtype}")
        for layer in range(blocks):
            prefix = f"blk.{layer}."
            for need in ("ffn_gate_exps.weight", "ffn_up_exps.weight",
                         "ffn_down_exps.weight", "ffn_gate_inp.weight"):
                if prefix + need not in infos:
                    raise QwenSmokeError(f"layer {layer} missing {need}")
        # Spot-check byte bounds across all tensors.
        for item in src.list_tensors():
            start, end = src.tensor_byte_range(item.name)
            if start < 0 or end < start or end > size:
                raise QwenSmokeError(
                    f"tensor {item.name} range [{start},{end}) outside file {size}")

        kept_raw = meta.get("moe_prune.kept_experts")
        kept_count = None
        original = int(meta.get("moe_prune.original_expert_count") or 0)
        if kept_raw is not None:
            if isinstance(kept_raw, (str, bytes)):
                raise QwenSmokeError("kept_experts metadata must be numeric")
            kept = [int(x) for x in kept_raw]
            if len(kept) != blocks * experts:
                raise QwenSmokeError(
                    f"kept_experts length {len(kept)} != blocks*experts {blocks * experts}")
            for layer in range(blocks):
                row = kept[layer * experts:(layer + 1) * experts]
                if len(set(row)) != experts or any(
                        v < 0 or v >= original for v in row):
                    raise QwenSmokeError(f"invalid kept_experts for layer {layer}")
            kept_count = len(kept)
    finally:
        src.close()

    return {
        "path": str(path),
        "name": str(meta.get("general.name", "")),
        "version": int(header.version),
        "tensors": int(header.tensor_count),
        "kv": int(header.kv_count),
        "blocks": blocks,
        "hidden": hidden,
        "experts": experts,
        "original_experts": original,
        "used": used,
        "expert_width": width,
        "kept": kept_count,
        "bytes": int(size),
    }


def _model_fingerprint(path: Path) -> tuple[int, str]:
    """Fast integrity fingerprint: size + hash of first/last megabyte."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(1 << 20))
        fh.seek(max(0, size - (1 << 20)))
        h.update(fh.read(1 << 20))
    return size, h.hexdigest()


def qwen4_real_layer_forward(path: Path, layer: int = 0) -> dict[str, Any]:
    """Execute a real Qwen4 MoE layer end-to-end through the native runner."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    before = _model_fingerprint(path)

    t0 = time.perf_counter()
    with QwenMoeGgufRunner(path, layer, device=device, max_gpu_experts=2) as runner:
        setup_s = time.perf_counter() - t0
        cfg = runner.config
        if cfg.arch != "qwen4exp":
            raise QwenSmokeError(f"runner arch {cfg.arch}")
        if cfg.num_experts != 160 or cfg.top_k != 8:
            raise QwenSmokeError(
                f"unexpected routing config experts={cfg.num_experts} top_k={cfg.top_k}")
        if runner.hidden_size != 2048 or runner.expert_width != 512:
            raise QwenSmokeError(
                f"unexpected dims hidden={runner.hidden_size} width={runner.expert_width}")
        if tuple(runner.router_weight.shape) != (160, 2048):
            raise QwenSmokeError(f"unexpected router shape {runner.router_weight.shape}")

        gen = torch.Generator(device="cpu").manual_seed(166 + layer)
        x_cpu = torch.randn(2, runner.hidden_size, generator=gen, dtype=torch.float32)
        x = x_cpu.to(device)
        t1 = time.perf_counter()
        y = runner.forward(x)
        forward_s = time.perf_counter() - t1
        if y.shape != x.shape or y.device.type != torch.device(device).type:
            raise QwenSmokeError(f"unexpected output {tuple(y.shape)} on {y.device}")
        if not torch.isfinite(y).all():
            raise QwenSmokeError("MoE layer produced NaN/Inf")
        norm = float(y.float().norm())
        if norm <= 0.0:
            raise QwenSmokeError("MoE layer produced an all-zero output")

        # Deterministic repeat (experts now resident in the LRU).
        y2 = runner.forward(x)
        repeat_diff = float((y.float() - y2.float()).abs().max())
        if repeat_diff > 1e-4:
            raise QwenSmokeError(f"non-deterministic MoE output: {repeat_diff}")

        # Distinct input must produce distinct output.
        x_other = torch.randn(2, runner.hidden_size, generator=gen, dtype=torch.float32).to(device)
        y_other = runner.forward(x_other)
        if not torch.isfinite(y_other).all():
            raise QwenSmokeError("second MoE forward produced NaN/Inf")
        if torch.allclose(y.float(), y_other.float(), atol=1e-5):
            raise QwenSmokeError("different inputs gave identical MoE output")

        stats = dict(runner.stats)
        if stats["route_calls"] != 3:
            raise QwenSmokeError(f"unexpected route_calls {stats['route_calls']}")
        if runtime_len := len(runner._hot):
            if runtime_len > 2:
                raise QwenSmokeError(f"expert LRU exceeded bound: {runtime_len}")
        if stats["ram_loads"] < 1:
            raise QwenSmokeError("no experts were decoded from the GGUF")
        output = {
            "layer": layer,
            "device": device,
            "config": {
                "experts": cfg.num_experts, "top_k": cfg.top_k,
                "hidden": runner.hidden_size, "expert_width": runner.expert_width,
                "routed_scale": float(cfg.routed_scale),
            },
            "out_shape": list(y.shape),
            "out_norm": norm,
            "repeat_max_diff": repeat_diff,
            "stats": stats,
            "setup_s": round(setup_s, 3),
            "forward_s": round(forward_s, 4),
        }

    after = _model_fingerprint(path)
    if before != after:
        raise QwenSmokeError("inference modified the source GGUF on disk")
    output["source_unchanged"] = True
    return output


# ---------------------------------------------------------------- tests ------
class RealQwenSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qwen35 = discover_qwen35()
        cls.qwen4 = discover_qwen4()
        cls.q35_report = inspect_qwen35(cls.qwen35)
        cls.q4_report = inspect_qwen4(cls.qwen4)

    def test_models_are_real_qwen_checkpoints(self):
        info35 = self.q35_report
        self.assertEqual(info35["name"], "Qwen3.5-9B")
        self.assertEqual(info35["blocks"], 32)
        self.assertEqual(info35["hidden"], 4096)
        self.assertEqual(info35["full_attention_interval"], 4)
        self.assertEqual(info35["attention_layers"], 8)
        self.assertEqual(info35["ssm_layers"], 24)
        self.assertEqual(info35["first_attention_layer"], 3)
        self.assertEqual(info35["vocab"], 248320)
        self.assertEqual(info35["dtype_embed"], "Q4_K")
        self.assertGreater(info35["bytes"], 1_000_000_000)

        info4 = self.q4_report
        self.assertEqual(info4["blocks"], 40)
        self.assertEqual(info4["hidden"], 2048)
        self.assertEqual(info4["experts"], 160)
        self.assertEqual(info4["original_experts"], 256)
        self.assertEqual(info4["used"], 8)
        self.assertEqual(info4["expert_width"], 512)
        self.assertEqual(info4["tensors"], 882)
        self.assertGreater(info4["bytes"], 1_000_000_000)

    def test_qwen35_real_q4k_weights_decode_natively(self):
        decoded = qwen35_real_weight_decode(self.qwen35)
        self.assertEqual(decoded["decoded_shape"], [3, 4096])
        self.assertEqual(decoded["parity_max_diff"], 0.0)
        self.assertGreater(decoded["max_abs"], 0.0)
        self.assertLess(decoded["max_abs"], 1.0)

    def test_qwen35_real_weights_run_cuda_rmsnorm_kernel(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        res = qwen35_real_cuda_rmsnorm(self.qwen35)
        self.assertEqual(res["shape"], [2, 4096])
        self.assertTrue(res["finite"])
        self.assertLess(res["max_diff"], 1e-3)

    def test_qwen4_real_moe_layer_runs_end_to_end(self):
        layer0 = qwen4_real_layer_forward(self.qwen4, layer=0)
        self.assertEqual(layer0["out_shape"], [2, 2048])
        self.assertGreater(layer0["out_norm"], 0.0)
        self.assertLess(layer0["repeat_max_diff"], 1e-4)
        self.assertTrue(layer0["source_unchanged"])
        self.assertEqual(layer0["stats"]["route_calls"], 3)
        self.assertGreaterEqual(layer0["stats"]["ram_loads"], 1)
        self.assertEqual(layer0["config"]["experts"], 160)
        self.assertEqual(layer0["config"]["top_k"], 8)

    def test_qwen4_second_layer_also_runs(self):
        layer7 = qwen4_real_layer_forward(self.qwen4, layer=7)
        self.assertEqual(layer7["layer"], 7)
        self.assertEqual(layer7["out_shape"], [2, 2048])
        self.assertTrue(layer7["source_unchanged"])

    def test_missing_paths_rejected(self):
        missing = self.qwen4.with_name("does-not-exist-qwen4.gguf")
        os.environ["ATLAS_QWEN4_GGUF"] = str(missing)
        try:
            with self.assertRaises(QwenSmokeError):
                discover_qwen4()
        finally:
            os.environ.pop("ATLAS_QWEN4_GGUF", None)
        bad = Path(self.qwen4).with_suffix(".bin")
        try:
            with QwenMoeGgufRunner(bad, 0, device="cpu"):  # noqa: SIM117
                self.fail("expected missing model error")
        except (FileNotFoundError, OSError, ValueError, InvalidModelError):
            pass


def run_smoke() -> dict[str, Any]:
    q35_path = discover_qwen35()
    q4_path = discover_qwen4()
    report = {
        "qwen35": inspect_qwen35(q35_path),
        "qwen4": inspect_qwen4(q4_path),
        "qwen35_q4k_decode": qwen35_real_weight_decode(q35_path),
        "qwen4_layer0": qwen4_real_layer_forward(q4_path, layer=0),
    }
    if torch.cuda.is_available():
        report["qwen35_cuda_rmsnorm"] = qwen35_real_cuda_rmsnorm(q35_path)
    return report


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RealQwenSmokeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        print(TOKEN + "_FAIL")
        return 1
    report = run_smoke()
    print(json.dumps(report, indent=2, default=str))
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
