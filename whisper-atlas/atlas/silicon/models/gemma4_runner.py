"""Gemma-4 MoE per-layer GGUF runner with lazy host-RAM expert decoding.

The GGUF remains a read-only mmap. Dense per-layer tensors are decoded once,
while fused gate/up and down expert matrices are sliced from the mmap and
decoded only after routing. A bounded LRU controls expert matrices resident on
CUDA. CUDA top-k routing uses the NVRTC-backed ATLAS kernel; CPU is supported
for correctness checks and environments without a GPU.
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

from atlas.moe.expert_ffn import dequantize_rows  # noqa: E402
from atlas.moe.expert_slice import ExpertSlicer, from_source  # noqa: E402
from atlas.moe.gemma4_moe import gemma4_moe_config, rms_norm  # noqa: E402
from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402


class Gemma4RunnerError(ValueError):
    """Unsupported Gemma GGUF metadata, tensor layout or execution input."""


@dataclass(frozen=True)
class _ResidentExpert:
    gate_up: torch.Tensor
    down: torch.Tensor
    scale: float


def _decode_vector(source: GgufTensorSource, name: str) -> torch.Tensor:
    try:
        values = np.asarray(source.dequantize_tensor(name), dtype=np.float32).reshape(-1).copy()
    except Exception as exc:
        raise Gemma4RunnerError(f"cannot decode vector tensor {name}: {exc}") from exc
    return torch.from_numpy(values)


class Gemma4GgufRunner:
    """Run the full dense-plus-routed FFN portion of one Gemma-4 MoE layer."""

    NORM_NAMES = ("ffn_norm", "post_ffw_norm_1", "pre_ffw_norm_2",
                  "post_ffw_norm_2", "post_ffw_norm")

    def __init__(self, gguf_path: str | Path, layer: int, *, device: str | torch.device = "cuda:0",
                 max_gpu_experts: int = 4) -> None:
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        if isinstance(max_gpu_experts, bool) or not isinstance(max_gpu_experts, int) or max_gpu_experts < 1:
            raise ValueError("max_gpu_experts must be a positive integer")
        self.device = torch.device(device if str(device).startswith("cpu") or torch.cuda.is_available() else "cpu")
        self.max_gpu_experts = max_gpu_experts
        self._source = GgufTensorSource(gguf_path, packed_quants=True)
        self._closed = False
        self._hot: OrderedDict[int, _ResidentExpert] = OrderedDict()
        self.stats = {"route_calls": 0, "ram_loads": 0, "gpu_hits": 0, "gpu_evictions": 0}
        try:
            metadata = self._source.metadata()
            if str(metadata.get("general.architecture", "")).lower() != "gemma4":
                raise Gemma4RunnerError("only Gemma-4 MoE GGUF layers are supported")
            self.config, self.dims = gemma4_moe_config(metadata)
            self.layer = layer
            self.hidden = self.dims.hidden
            self._names = {info.name for info in self._source.list_tensors()}
            prefix = f"blk.{layer}."
            names = {
                "router": prefix + "ffn_gate_inp.weight",
                "router_scale": prefix + "ffn_gate_inp.scale",
                "gate_up": prefix + "ffn_gate_up_exps.weight",
                "expert_down": prefix + "ffn_down_exps.weight",
                "expert_scale": prefix + "ffn_down_exps.scale",
                "dense_gate": prefix + "ffn_gate.weight",
                "dense_up": prefix + "ffn_up.weight",
                "dense_down": prefix + "ffn_down.weight",
                "layer_scale": prefix + "layer_output_scale.weight",
            }
            names.update({f"norm_{name}": prefix + name + ".weight" for name in self.NORM_NAMES})
            missing = [name for name in names.values() if name not in self._names]
            if missing:
                raise Gemma4RunnerError(f"layer {layer} is missing required GGUF tensors: {missing}")
            self._tensor_names = names
            self._router = self._matrix(names["router"], (self.config.num_experts, self.hidden)).to(
                self.device, dtype=torch.float32)
            self._router_scale = _decode_vector(self._source, names["router_scale"]).to(
                self.device, dtype=torch.float32)
            if self._router_scale.shape != (self.hidden,):
                raise Gemma4RunnerError("ffn_gate_inp.scale has wrong hidden width")
            self._router_expert_scales = _decode_vector(self._source, names["expert_scale"])
            if self._router_expert_scales.shape != (self.config.num_experts,):
                raise Gemma4RunnerError("ffn_down_exps.scale must have one value per expert")

            self._gate_up_slicer = from_source(self._source, names["gate_up"],
                                               n_experts=self.config.num_experts, shape_order="ggml")
            self._down_slicer = from_source(self._source, names["expert_down"],
                                            n_experts=self.config.num_experts, shape_order="ggml")
            if self._gate_up_slicer.in_features != self.hidden or self._gate_up_slicer.out_features != 2 * self.dims.expert_ff:
                raise Gemma4RunnerError("fused gate/up expert geometry does not match metadata")
            if self._down_slicer.in_features != self.dims.expert_ff or self._down_slicer.out_features != self.hidden:
                raise Gemma4RunnerError("down expert geometry does not match metadata")

            self._dense_gate = self._matrix(names["dense_gate"], (self.dims.dense_ff, self.hidden)).to(self.device)
            self._dense_up = self._matrix(names["dense_up"], (self.dims.dense_ff, self.hidden)).to(self.device)
            self._dense_down = self._matrix(names["dense_down"], (self.hidden, self.dims.dense_ff)).to(self.device)
            self._norms = {name: _decode_vector(self._source, names[f"norm_{name}"]).to(self.device)
                           for name in self.NORM_NAMES}
            if any(value.shape != (self.hidden,) for value in self._norms.values()):
                raise Gemma4RunnerError("Gemma-4 norm tensor has wrong hidden width")
            scale = _decode_vector(self._source, names["layer_scale"])
            if scale.numel() != 1 or not torch.isfinite(scale).all():
                raise Gemma4RunnerError("layer_output_scale must contain one finite value")
            self.layer_scale = float(scale[0])
        except BaseException:
            self.close()
            raise

    def _matrix(self, name: str, expected: tuple[int, int]) -> torch.Tensor:
        infos = {info.name: info for info in self._source.list_tensors()}
        info = infos[name]
        if len(info.shape) != 2:
            raise Gemma4RunnerError(f"{name} must be a rank-2 matrix, got {info.shape}")
        in_features, out_features = map(int, info.shape)
        if (out_features, in_features) != expected:
            raise Gemma4RunnerError(f"{name} matrix is {(out_features, in_features)}, expected {expected}")
        try:
            arr = dequantize_rows(self._source.read_tensor_view(name), info.dtype, in_features, 0, out_features)
        except Exception as exc:
            raise Gemma4RunnerError(f"cannot decode matrix tensor {name}: {exc}") from exc
        return torch.from_numpy(np.array(arr, dtype=np.float32, order="C", copy=True))

    def _expert(self, expert: int) -> _ResidentExpert:
        found = self._hot.get(expert)
        if found is not None:
            self._hot.move_to_end(expert)
            self.stats["gpu_hits"] += 1
            return found
        gate_up = dequantize_rows(self._gate_up_slicer.view(expert), self._gate_up_slicer.ggml_type,
                                  self._gate_up_slicer.in_features, 0, self._gate_up_slicer.out_features)
        down = dequantize_rows(self._down_slicer.view(expert), self._down_slicer.ggml_type,
                               self._down_slicer.in_features, 0, self._down_slicer.out_features)
        host_gate = torch.from_numpy(np.array(gate_up, dtype=np.float32, order="C", copy=True))
        host_down = torch.from_numpy(np.array(down, dtype=np.float32, order="C", copy=True))
        if self.device.type == "cuda":
            host_gate, host_down = host_gate.pin_memory(), host_down.pin_memory()
        resident = _ResidentExpert(host_gate.to(self.device, non_blocking=self.device.type == "cuda"),
                                   host_down.to(self.device, non_blocking=self.device.type == "cuda"),
                                   float(self._router_expert_scales[expert]))
        self.stats["ram_loads"] += 1
        while len(self._hot) >= self.max_gpu_experts:
            self._hot.popitem(last=False)
            self.stats["gpu_evictions"] += 1
        self._hot[expert] = resident
        return resident

    def _route(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.is_cuda and 8 <= self.config.num_experts <= 256:
            from atlas.silicon.kernels.moe_router_cu import topk_softmax
            return topk_softmax(logits.contiguous(), self.config.top_k, renormalize=True)
        probs = torch.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, self.config.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        return weights, indices

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the residual dense + routed GeGLU block on ``[..., tokens, H]``."""
        if self._closed:
            raise RuntimeError("runner is closed")
        if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_floating_point():
            raise TypeError("hidden_states must be a floating-point torch tensor")
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.hidden:
            raise ValueError(f"hidden_states must have shape (..., tokens, {self.hidden})")
        if hidden_states.device != self.device:
            raise ValueError(f"hidden_states must be on runner device {self.device}")
        if not torch.isfinite(hidden_states).all():
            raise ValueError("hidden_states must be finite")
        shape, dtype = hidden_states.shape, hidden_states.dtype
        x = hidden_states.reshape(-1, self.hidden).float()
        if x.shape[0] == 0:
            return torch.empty_like(hidden_states)

        dense_input = rms_norm(x, self._norms["ffn_norm"], self.dims.eps).float()
        dense = F.gelu(dense_input @ self._dense_gate.T, approximate="tanh")
        dense = (dense * (dense_input @ self._dense_up.T)) @ self._dense_down.T
        dense = rms_norm(dense, self._norms["post_ffw_norm_1"], self.dims.eps).float()

        router_input = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.dims.eps) * x
        router_input = router_input * self._router_scale * (self.hidden ** -0.5)
        weights, indices = self._route(router_input @ self._router.T)
        expert_input = rms_norm(x, self._norms["pre_ffw_norm_2"], self.dims.eps).float()
        routed = torch.zeros_like(x)
        for expert_tensor in torch.unique(indices):
            expert = int(expert_tensor.item())
            token_index, slot_index = torch.nonzero(indices == expert, as_tuple=True)
            ew = self._expert(expert)
            selected = expert_input.index_select(0, token_index)
            gate, up = F.linear(selected, ew.gate_up).split(self.dims.expert_ff, dim=-1)
            activation = F.gelu(gate, approximate="tanh") * up
            result = F.linear(activation, ew.down) * ew.scale
            result = result * weights[token_index, slot_index].unsqueeze(-1)
            routed.index_add_(0, token_index, result)
        self.stats["route_calls"] += 1
        routed = rms_norm(routed, self._norms["post_ffw_norm_2"], self.dims.eps).float()
        combined = rms_norm(dense + routed, self._norms["post_ffw_norm"], self.dims.eps).float()
        return ((x + combined) * self.layer_scale).reshape(shape).to(dtype)

    __call__ = forward

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        for name in ("_gate_up_slicer", "_down_slicer"):
            slicer = getattr(self, name, None)
            if slicer is not None:
                slicer.release()
        self._hot.clear()
        self._source.close()
        self._closed = True

    def __enter__(self) -> "Gemma4GgufRunner":
        if self._closed:
            raise RuntimeError("runner is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_smoke_model(path: Path) -> None:
    """Create a real minimal Gemma-4 GGUF for self-contained smoke execution."""
    rng = np.random.default_rng(930)
    experts, hidden, width, dense_width = 8, 8, 4, 6
    arrays: dict[str, tuple[tuple[int, ...], int, bytes]] = {}

    def f16(name: str, matrix: np.ndarray, gguf_dims: tuple[int, ...]) -> None:
        arrays[name] = (gguf_dims, 1, matrix.astype("<f2").tobytes())

    def f32(name: str, values: np.ndarray, dims: tuple[int, ...]) -> None:
        arrays[name] = (dims, 0, np.asarray(values, dtype="<f4").tobytes())

    f16("blk.0.ffn_gate_up_exps.weight", rng.normal(0, .1, (experts, 2 * width, hidden)),
        (hidden, 2 * width, experts))
    f16("blk.0.ffn_down_exps.weight", rng.normal(0, .1, (experts, hidden, width)),
        (width, hidden, experts))
    f16("blk.0.ffn_gate_inp.weight", rng.normal(0, .2, (experts, hidden)), (hidden, experts))
    f32("blk.0.ffn_gate_inp.scale", np.ones(hidden), (hidden,))
    f32("blk.0.ffn_down_exps.scale", np.ones(experts), (experts,))
    f16("blk.0.ffn_gate.weight", rng.normal(0, .1, (dense_width, hidden)), (hidden, dense_width))
    f16("blk.0.ffn_up.weight", rng.normal(0, .1, (dense_width, hidden)), (hidden, dense_width))
    f16("blk.0.ffn_down.weight", rng.normal(0, .1, (hidden, dense_width)), (dense_width, hidden))
    for norm in Gemma4GgufRunner.NORM_NAMES:
        f32(f"blk.0.{norm}.weight", np.ones(hidden), (hidden,))
    f32("blk.0.layer_output_scale.weight", np.ones(1), (1,))

    kv = [
        _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("gemma4"),
        _gguf_string("gemma4.expert_count") + struct.pack("<II", 4, experts),
        _gguf_string("gemma4.expert_used_count") + struct.pack("<II", 4, 2),
        _gguf_string("gemma4.expert_feed_forward_length") + struct.pack("<II", 4, width),
        _gguf_string("gemma4.feed_forward_length") + struct.pack("<II", 4, dense_width),
        _gguf_string("gemma4.embedding_length") + struct.pack("<II", 4, hidden),
        _gguf_string("gemma4.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1e-6),
    ]
    infos, payload = bytearray(), bytearray()
    for name, (dims, qtype, raw) in arrays.items():
        offset = (len(payload) + 31) & ~31
        payload.extend(bytes(offset - len(payload)))
        payload.extend(raw)
        infos.extend(_gguf_string(name))
        infos.extend(struct.pack("<I", len(dims)))
        infos.extend(struct.pack("<" + "Q" * len(dims), *dims))
        infos.extend(struct.pack("<IQ", qtype, offset))
    prefix = b"GGUF" + struct.pack("<IQQ", 3, len(arrays), len(kv)) + b"".join(kv) + infos
    data_start = (len(prefix) + 31) & ~31
    path.write_bytes(prefix + bytes(data_start - len(prefix)) + payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", help="Gemma-4 GGUF; defaults to a generated miniature smoke model")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-gpu-experts", type=int, default=4)
    args = parser.parse_args(argv)
    smoke_file = args.gguf is None
    path = Path(args.gguf) if args.gguf else _ROOT / f".gemma4-smoke-{uuid4().hex}.gguf"
    if smoke_file:
        _write_smoke_model(path)
    try:
        with Gemma4GgufRunner(path, args.layer, device=args.device,
                              max_gpu_experts=args.max_gpu_experts) as runner:
            hidden = torch.randn(2, runner.hidden, device=runner.device, dtype=torch.float32)
            result = runner.forward(hidden)
            if result.shape != hidden.shape or not torch.isfinite(result).all():
                raise RuntimeError("Gemma-4 smoke produced invalid output")
            print(f"GEMMA4_READY layer={runner.layer} experts={runner.config.num_experts} "
                  f"top_k={runner.config.top_k} hidden={runner.hidden} device={runner.device} "
                  f"ram_loads={runner.stats['ram_loads']} evictions={runner.stats['gpu_evictions']}")
            print("SILICON093_GEMMA4_RUNNER_OK")
    finally:
        if smoke_file:
            path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
