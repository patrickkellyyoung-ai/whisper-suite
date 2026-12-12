"""VRAM budget estimator / layer-split planner for dual-GPU boxes (ATLAS-143).

Given a transformer shape, a weight dtype and each GPU's ``free_vram - reserve``
budget, compute where every layer lives: contiguous blocks on GPU0, then GPU1,
then the CPU for whatever does not fit.  The token embedding goes on the first
GPU, the final norm + LM head on the last GPU that hosts layers; each GPU layer
also pays for its KV cache.  Pure arithmetic: no torch or CUDA import needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from atlas.errors import AtlasError, OutOfMemoryError

MB = 1024 * 1024

# bytes per weight element
BYTES_PER_PARAM = {
    "F32": 4.0, "F16": 2.0, "BF16": 2.0, "I8": 1.0,
    "Q8_0": 34 / 32,   # 32 int8 + one f16 scale per block
    "Q4_0": 18 / 32,   # 16 bytes of nibbles + one f16 scale per block
}


class PlannerInputError(AtlasError):
    def __init__(self, message: str):
        super().__init__(code="PLANNER_INPUT", subsystem="MEMORY", message=message)


@dataclass(frozen=True)
class ModelShape:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    vocab_size: int
    tie_embeddings: bool = False
    attn_bias: bool = False  # Qwen2-style QKV biases

    def __post_init__(self) -> None:
        for f in ("num_layers", "hidden_size", "intermediate_size", "num_heads", "num_kv_heads", "vocab_size"):
            if not isinstance(getattr(self, f), int) or getattr(self, f) < 1:
                raise PlannerInputError(f"{f} must be a positive int")
        if self.hidden_size % self.num_heads:
            raise PlannerInputError("hidden_size must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise PlannerInputError("num_heads must be divisible by num_kv_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def layer_params(self) -> int:
        h, kv = self.hidden_size, self.num_kv_heads * self.head_dim
        p = h * h + 2 * h * kv + h * h            # q, k, v, o
        p += 3 * h * self.intermediate_size        # gate, up, down
        p += 2 * h                                 # two RMSNorms
        if self.attn_bias:
            p += h + 2 * kv
        return p

    def embed_params(self) -> int:
        return self.vocab_size * self.hidden_size

    def head_params(self) -> int:
        """Final norm + LM head (the head matrix is shared with the embedding when tied)."""
        return self.hidden_size + (0 if self.tie_embeddings else self.vocab_size * self.hidden_size)

    def total_params(self) -> int:
        return self.num_layers * self.layer_params() + self.embed_params() + self.head_params()


LLAMA2_7B = ModelShape(32, 4096, 11008, 32, 32, 32000)
LLAMA3_8B = ModelShape(32, 4096, 14336, 32, 8, 128256)
QWEN2_7B = ModelShape(28, 3584, 18944, 28, 4, 152064, attn_bias=True)


@dataclass(frozen=True)
class DeviceBudget:
    name: str
    free_mb: float
    reserve_mb: float = 0.0

    @property
    def usable_bytes(self) -> int:
        return int(max(0.0, self.free_mb - self.reserve_mb) * MB)


def _w_bytes(params: int, dtype: str) -> int:
    if dtype not in BYTES_PER_PARAM:
        raise PlannerInputError(f"unknown dtype {dtype!r}; known: {sorted(BYTES_PER_PARAM)}")
    return int(round(params * BYTES_PER_PARAM[dtype]))


def kv_bytes_per_layer(shape: ModelShape, ctx_len: int, kv_dtype: str = "F16", batch: int = 1) -> int:
    if ctx_len < 0 or batch < 1:
        raise PlannerInputError("ctx_len must be >= 0 and batch >= 1")
    return int(2 * batch * ctx_len * shape.num_kv_heads * shape.head_dim * BYTES_PER_PARAM[kv_dtype])


@dataclass
class SplitPlan:
    shape: ModelShape
    dtype: str
    layer_device: list[str]                 # device name per layer index
    embed_device: str
    head_device: str
    used_bytes: dict[str, int]              # per device incl. KV
    budget_bytes: dict[str, int]
    layer_bytes: int
    kv_bytes_layer: int
    warnings: list[str] = field(default_factory=list)

    def layers_on(self, device: str) -> list[int]:
        return [i for i, d in enumerate(self.layer_device) if d == device]

    @property
    def gpu_layer_count(self) -> int:
        return sum(1 for d in self.layer_device if d != "cpu")

    @property
    def fits_fully_on_gpu(self) -> bool:
        return self.gpu_layer_count == len(self.layer_device) and self.embed_device != "cpu" and self.head_device != "cpu"

    def ranges(self) -> dict[str, tuple[int, int] | None]:
        out: dict[str, tuple[int, int] | None] = {}
        for d in dict.fromkeys(self.layer_device):
            idx = self.layers_on(d)
            out[d] = (idx[0], idx[-1])
        return out

    def to_dict(self) -> dict:
        return {"dtype": self.dtype, "layers": len(self.layer_device), "layer_device": self.layer_device,
                "ranges": self.ranges(), "embed_device": self.embed_device, "head_device": self.head_device,
                "used_mb": {k: round(v / MB, 1) for k, v in self.used_bytes.items()},
                "budget_mb": {k: round(v / MB, 1) for k, v in self.budget_bytes.items()},
                "fits_fully_on_gpu": self.fits_fully_on_gpu, "warnings": self.warnings}


def plan_layer_split(shape: ModelShape, dtype: str, gpus: list[DeviceBudget], *, ctx_len: int = 2048,
                     kv_dtype: str = "F16", batch: int = 1, cpu_ram_mb: float | None = None) -> SplitPlan:
    """Plan GPU0 -> GPU1 -> CPU layer placement.

    Raises ``OutOfMemoryError`` when the CPU share would exceed ``cpu_ram_mb`` (if given).
    """
    names = [g.name for g in gpus]
    if len(set(names)) != len(names) or "cpu" in names:
        raise PlannerInputError("GPU names must be unique and not 'cpu'")
    layer_w = _w_bytes(shape.layer_params(), dtype)
    kv = kv_bytes_per_layer(shape, ctx_len, kv_dtype, batch)
    per_layer = layer_w + kv
    embed_b = _w_bytes(shape.embed_params(), dtype)
    head_b = _w_bytes(shape.head_params(), dtype)
    budget = {g.name: g.usable_bytes for g in gpus}
    warnings: list[str] = []

    def greedy(reserved: dict[str, int]) -> tuple[list[str], dict[str, int]]:
        """Contiguous fill GPU0 -> GPU1 -> CPU, after setting aside ``reserved`` bytes per GPU."""
        used = {g.name: reserved.get(g.name, 0) for g in gpus}
        used["cpu"] = 0
        devs: list[str] = []
        gi = 0
        for _ in range(shape.num_layers):
            while gi < len(gpus) and used[gpus[gi].name] + per_layer > budget[gpus[gi].name]:
                gi += 1
            name = gpus[gi].name if gi < len(gpus) else "cpu"
            devs.append(name)
            used[name] += per_layer
        return devs, used

    # Policy: GPU layers come first.  Embedding and LM head go on the GPUs only when that does not
    # cost a single GPU layer, so adding VRAM can never reduce the number of GPU layers.
    layer_dev, used = greedy({})
    embed_dev = head_dev = "cpu"
    if gpus:
        first = gpus[0].name
        on_gpu_b = [d for d in layer_dev if d != "cpu"]
        # head prefers the device hosting the final GPU layer, then the later GPUs, then earlier ones
        pref = ([on_gpu_b[-1]] if on_gpu_b else []) + [n for n in reversed(names) if not on_gpu_b or n != on_gpu_b[-1]]
        for cand in pref:
            reserve = {first: embed_b}
            reserve[cand] = reserve.get(cand, 0) + head_b
            if not all(reserve[n] <= budget[n] for n in reserve):
                continue
            dev_a, used_a = greedy(reserve)
            if dev_a.count("cpu") == layer_dev.count("cpu"):
                layer_dev, used = dev_a, used_a
                embed_dev, head_dev = first, cand
                break
        if embed_dev == "cpu":  # leftover-only placement
            if used[first] + embed_b <= budget[first]:
                embed_dev = first
                used[first] += embed_b
            else:
                warnings.append("embedding kept on CPU (no spare VRAM on the first GPU)")
        if head_dev == "cpu":
            on_gpu = [d for d in layer_dev if d != "cpu"]
            cand = on_gpu[-1] if on_gpu else None
            if cand and used[cand] + head_b <= budget[cand]:
                head_dev = cand
                used[cand] += head_b
            else:
                warnings.append("LM head runs on CPU (no spare VRAM)")
    else:
        warnings.append("no GPUs supplied; everything on CPU")
    if embed_dev == "cpu":
        used["cpu"] += embed_b
    if head_dev == "cpu":
        used["cpu"] += head_b

    # moved-back layers must keep the plan contiguous (GPU blocks then CPU tail)
    for i in range(1, len(layer_dev)):
        if layer_dev[i - 1] == "cpu" and layer_dev[i] != "cpu":
            raise AssertionError("non-contiguous plan")  # unreachable by construction

    if cpu_ram_mb is not None and used["cpu"] > cpu_ram_mb * MB:
        raise OutOfMemoryError(cause=f"CPU share {used['cpu'] / MB:.0f} MB exceeds cpu_ram_mb={cpu_ram_mb:.0f}")
    budget["cpu"] = int(cpu_ram_mb * MB) if cpu_ram_mb is not None else 0
    return SplitPlan(shape, dtype, layer_dev, embed_dev, head_dev, used, budget, layer_w, kv, warnings)


def estimate_model_mb(shape: ModelShape, dtype: str) -> float:
    return _w_bytes(shape.total_params(), dtype) / MB


def weight_bytes(params: int, dtype: str) -> int:
    """Bytes needed for `params` weights stored as `dtype` (public wrapper for reporters)."""
    return _w_bytes(params, dtype)

