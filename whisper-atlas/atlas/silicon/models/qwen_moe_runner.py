"""RAM-backed Qwen MoE GGUF layer runner with lazy CUDA expert residency.

Loads Qwen2/3 MoE and Qwen3.5/Qwen4 expert stacks from GGUF via read-only
mmap slices. Only selected experts are decoded and promoted into a bounded
CUDA LRU. Routing uses ATLAS's NVRTC top-k softmax kernel on CUDA; CPU execution
is provided for validation and machines without a CUDA device.
"""
from __future__ import annotations

import argparse
import struct
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.moe.config import MoEConfig, from_gguf_metadata  # noqa: E402
from atlas.moe.expert_ffn import dequantize_rows  # noqa: E402
from atlas.moe.expert_slice import ExpertSlicer, layers_with_experts, slice_layer  # noqa: E402
from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

QWEN_MOE_ARCHES = frozenset({"qwen2moe", "qwen3moe", "qwen35moe", "qwen4exp"})
_ARCH_ALIASES = {"qwen3.5moe": "qwen35moe", "qwen3_5moe": "qwen35moe",
                 "qwen3.6moe": "qwen35moe", "qwen3_6moe": "qwen35moe",
                 "qwen4": "qwen4exp", "qwen4moe": "qwen4exp"}


class QwenMoeRunnerError(ValueError):
    """GGUF metadata, layer tensors or execution inputs are invalid."""


def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_smoke_model(path: Path) -> None:
    """Write a real, minimal Qwen3MoE GGUF used by the no-argument smoke run."""
    rng = np.random.default_rng(920)
    experts, hidden, width = 8, 8, 8
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for name, shape in (("blk.0.ffn_gate_exps.weight", (experts, width, hidden)),
                        ("blk.0.ffn_up_exps.weight", (experts, width, hidden)),
                        ("blk.0.ffn_down_exps.weight", (experts, hidden, width))):
        data = (rng.standard_normal(shape) * 0.08).astype("<f2").tobytes()
        # GGUF dimensions are innermost-first; contiguous bytes remain [E,out,in].
        gguf_dims = (hidden, width, experts) if "down" not in name else (width, hidden, experts)
        tensors.append((name, gguf_dims, 1, data))
    router = (rng.standard_normal((experts, hidden)) * 0.2).astype("<f2")
    tensors.append(("blk.0.ffn_gate_inp.weight", (hidden, experts), 1, router.tobytes()))

    metadata = [
        _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("qwen3moe"),
        _gguf_string("qwen3moe.expert_count") + struct.pack("<II", 4, experts),
        _gguf_string("qwen3moe.expert_used_count") + struct.pack("<II", 4, 2),
    ]
    infos = bytearray()
    data_blob = bytearray()
    for name, dims, qtype, raw in tensors:
        offset = (len(data_blob) + 31) & ~31
        data_blob.extend(bytes(offset - len(data_blob)))
        data_blob.extend(raw)
        infos.extend(_gguf_string(name))
        infos.extend(struct.pack("<I", len(dims)))
        infos.extend(struct.pack("<" + "Q" * len(dims), *dims))
        infos.extend(struct.pack("<IQ", qtype, offset))
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    prefix = header + b"".join(metadata) + infos
    data_start = (len(prefix) + 31) & ~31
    path.write_bytes(prefix + bytes(data_start - len(prefix)) + data_blob)


@dataclass(frozen=True)
class ExpertOnDevice:
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


class QwenMoeGgufRunner:
    """Execute one Qwen MoE FFN layer with mmap-hosted cold experts.

    Construct with a GGUF path and MoE layer number. The model file remains
    memory-mapped while the runner is open; cold expert blocks therefore stay
    in OS-managed host RAM and are decoded only when routed. ``max_gpu_experts``
    bounds decoded weights resident on the selected CUDA device.
    """

    def __init__(self, gguf_path: str | Path, layer: int, *, device: str | torch.device = "cuda:0",
                 max_gpu_experts: int = 2) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        if isinstance(max_gpu_experts, bool) or not isinstance(max_gpu_experts, int) or max_gpu_experts < 1:
            raise ValueError("max_gpu_experts must be a positive integer")
        self.device = torch.device(device if str(device).startswith("cpu") or torch.cuda.is_available() else "cpu")
        self.max_gpu_experts = max_gpu_experts
        self._source = GgufTensorSource(gguf_path, packed_quants=True)
        self._closed = False
        self._hot: OrderedDict[int, ExpertOnDevice] = OrderedDict()
        self.stats = {"route_calls": 0, "ram_loads": 0, "gpu_hits": 0, "gpu_evictions": 0}
        try:
            metadata = self._source.metadata()
            arch = str(metadata.get("general.architecture", "")).lower()
            arch = _ARCH_ALIASES.get(arch, arch)
            if arch not in QWEN_MOE_ARCHES:
                raise QwenMoeRunnerError(f"unsupported Qwen MoE architecture {arch!r}")
            metadata = dict(metadata)
            metadata["general.architecture"] = arch
            config = from_gguf_metadata(metadata)
            if config.arch != arch:
                config = MoEConfig(**{**config.to_dict(), "arch": arch})
            self.config = config
            available = layers_with_experts(self._source)
            if layer not in available:
                raise QwenMoeRunnerError(f"layer {layer} has no stacked gate/up/down expert weights; available={available}")
            self.layer = layer
            self._slicers: dict[str, ExpertSlicer] = slice_layer(
                self._source, layer, n_experts=config.num_experts, shape_order="ggml")
            self.hidden_size = self._slicers["gate"].in_features
            self.expert_width = self._slicers["gate"].out_features
            if self._slicers["up"].describe()["shape"] != (self.expert_width, self.hidden_size):
                raise QwenMoeRunnerError("gate/up expert matrix shapes differ")
            if self._slicers["down"].describe()["shape"] != (self.hidden_size, self.expert_width):
                raise QwenMoeRunnerError("down expert matrix shape does not map expert width to hidden size")
            self.router_weight = self._load_router(arch, layer)
        except BaseException:
            self.close()
            raise

    def _load_router(self, arch: str, layer: int) -> torch.Tensor:
        infos = {info.name: info for info in self._source.list_tensors()}
        names = set(infos)
        candidates = [f"blk.{layer}.ffn_gate_inp.weight", f"blk.{layer}.ffn_gate_inp"]
        name = next((candidate for candidate in candidates if candidate in names), None)
        if name is None:
            raise QwenMoeRunnerError(f"missing router tensor for layer {layer}; tried {candidates}")
        try:
            arr = np.asarray(self._source.dequantize_tensor(name), dtype=np.float32)
        except Exception as exc:
            raise QwenMoeRunnerError(f"cannot decode router tensor {name}: {exc}") from exc
        if arr.ndim != 2:
            raise QwenMoeRunnerError(f"router tensor {name} must be a matrix, got {arr.shape}")
        stored_shape = tuple(infos[name].shape)
        if stored_shape == (self.hidden_size, self.config.num_experts):
            # GGUF stores ne0 first; the flattened payload is row-major [E,H].
            router = arr.reshape(-1).reshape(self.config.num_experts, self.hidden_size)
        elif stored_shape == (self.config.num_experts, self.hidden_size):
            router = arr.reshape(self.config.num_experts, self.hidden_size)
        else:
            raise QwenMoeRunnerError(
                f"router {name} has shape {arr.shape}; expected {(self.config.num_experts, self.hidden_size)} "
                f"or its transpose")
        return torch.from_numpy(np.ascontiguousarray(router)).to(self.device, dtype=torch.float32)

    def _materialize_expert(self, expert: int) -> ExpertOnDevice:
        cached = self._hot.get(expert)
        if cached is not None:
            self._hot.move_to_end(expert)
            self.stats["gpu_hits"] += 1
            return cached
        matrices = []
        for kind in ("gate", "up", "down"):
            slicer = self._slicers[kind]
            view = slicer.view(expert)
            if slicer.ggml_type.name == "IQ4_XS":
                from atlas.quant.i_quants import dequantize_iq4_xs
                decoded = dequantize_iq4_xs(view, slicer.in_features * slicer.out_features).reshape(
                    slicer.out_features, slicer.in_features)
            else:
                decoded = dequantize_rows(view, slicer.ggml_type, slicer.in_features, 0, slicer.out_features)
            # Own the decoded host buffer independently of the mmap view.
            host = torch.from_numpy(np.array(decoded, dtype=np.float16, order="C", copy=True))
            if self.device.type == "cuda":
                host = host.pin_memory()
            matrices.append(host.to(self.device, non_blocking=self.device.type == "cuda"))
        weights = ExpertOnDevice(*matrices)
        self.stats["ram_loads"] += 1
        while len(self._hot) >= self.max_gpu_experts:
            self._hot.popitem(last=False)
            self.stats["gpu_evictions"] += 1
        self._hot[expert] = weights
        return weights

    def _route(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.routing_func == "softmax":
            if logits.is_cuda:
                from atlas.silicon.kernels.moe_router_cu import topk_softmax
                return topk_softmax(logits.contiguous(), self.config.top_k,
                                    renormalize=self.config.norm_topk_prob)
            probs = torch.softmax(logits, dim=-1)
        else:
            probs = torch.sigmoid(logits)
        values, indices = torch.topk(probs, self.config.top_k, dim=-1)
        if self.config.norm_topk_prob:
            values = values / values.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(values.dtype).tiny)
        return values, indices

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run this layer's routed SwiGLU FFN on ``[..., hidden_size]`` states."""
        if self._closed:
            raise RuntimeError("runner is closed")
        if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_floating_point():
            raise TypeError("hidden_states must be a floating-point torch tensor")
        if hidden_states.shape[-1] != self.hidden_size or hidden_states.ndim < 1:
            raise ValueError(f"hidden_states must end with hidden_size={self.hidden_size}")
        if hidden_states.device != self.device:
            raise ValueError(f"hidden_states must be on runner device {self.device}")
        if hidden_states.numel() == 0:
            return torch.empty_like(hidden_states)
        original_shape, original_dtype = hidden_states.shape, hidden_states.dtype
        x = hidden_states.reshape(-1, self.hidden_size).to(torch.float32)
        logits = x @ self.router_weight.T
        weights, indices = self._route(logits)
        output = torch.zeros_like(x)
        for expert_tensor in torch.unique(indices):
            expert = int(expert_tensor.item())
            token_idx, slot_idx = torch.nonzero(indices == expert, as_tuple=True)
            expert_x = x.index_select(0, token_idx).to(torch.float16)
            ew = self._materialize_expert(expert)
            gated = F.silu(F.linear(expert_x, ew.gate)) * F.linear(expert_x, ew.up)
            expert_out = F.linear(gated, ew.down).to(torch.float32)
            contribution = expert_out * weights[token_idx, slot_idx].unsqueeze(-1)
            output.index_add_(0, token_idx, contribution)
        self.stats["route_calls"] += 1
        return (output * float(self.config.routed_scale)).reshape(original_shape).to(original_dtype)

    __call__ = forward

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        for slicer in getattr(self, "_slicers", {}).values():
            slicer.release()
        self._hot.clear()
        self._source.close()
        self._closed = True

    def __enter__(self) -> "QwenMoeGgufRunner":
        if self._closed:
            raise RuntimeError("runner is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", help="Qwen MoE GGUF model file; defaults to a tiny generated smoke model")
    parser.add_argument("--layer", type=int, default=0, help="MoE layer index to load")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-gpu-experts", type=int, default=2)
    args = parser.parse_args(argv)
    if args.gguf:
        path = Path(args.gguf)
        smoke_path = False
    else:
        path = _ROOT / f".qwen-moe-smoke-{uuid4().hex}.gguf"
        smoke_path = True
        _write_smoke_model(path)
    try:
        with QwenMoeGgufRunner(path, args.layer, device=args.device,
                               max_gpu_experts=args.max_gpu_experts) as runner:
            sample = torch.randn(2, runner.hidden_size, device=runner.device, dtype=torch.float32)
            output = runner.forward(sample)
            if output.shape != sample.shape or not torch.isfinite(output).all():
                raise RuntimeError("Qwen MoE runner smoke produced invalid output")
            print(f"QWEN_MOE_READY arch={runner.config.arch} layer={runner.layer} "
                  f"experts={runner.config.num_experts} top_k={runner.config.top_k} "
                  f"hidden={runner.hidden_size} expert_width={runner.expert_width} device={runner.device} "
                  f"ram_loads={runner.stats['ram_loads']} evictions={runner.stats['gpu_evictions']}")
            print("SILICON092_QWEN_MOE_RUNNER_OK")
    finally:
        if smoke_path:
            path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
