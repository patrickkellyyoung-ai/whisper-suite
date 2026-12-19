"""Pure-Silicon dense Qwen GGUF runner built on ATLAS's native transformer.

The runner reads GGUF tensors through the mmap tensor source, maps both
GGUF-native and HuggingFace-style tensor names to the registered Qwen
architecture, and executes the full causal decoder with CPU or CUDA Torch
kernels. No llama.cpp runtime is used. Model-specific tensors unsupported by
the currently registered dense Qwen implementation fail with a named error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.backends.universal_transformer import (  # noqa: E402
    ModelConfig, Placement, UniversalTransformer, UniversalTransformerError, get_architecture,
    _load_tensor,
)
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

QWEN_DENSE_ARCHES = frozenset({"qwen2", "qwen2.5", "qwen3", "qwen35"})
_QWEN_ALIAS = {"qwen2.5": "qwen2", "qwen3": "qwen2", "qwen35": "qwen2"}


class QwenDenseRunnerError(ValueError):
    """Invalid or unsupported dense Qwen GGUF model."""


def _config(meta: dict[str, Any], infos: dict[str, Any], arch: str) -> ModelConfig:
    prefix = str(meta.get("general.architecture", arch))
    def get(name: str, fallback: Any = None) -> Any:
        return meta.get(f"{prefix}.{name}", fallback)

    embed = infos.get("token_embd.weight") or infos.get("model.embed_tokens.weight")
    if embed is None:
        raise QwenDenseRunnerError("GGUF is missing token_embd.weight / model.embed_tokens.weight")
    if len(embed.shape) != 2:
        raise QwenDenseRunnerError("token embedding tensor must be a matrix")
    vocab, hidden = map(int, embed.shape)
    heads = int(get("attention.head_count", 0))
    cfg = ModelConfig(
        arch="qwen2", vocab=vocab, hidden=int(get("embedding_length", hidden)),
        layers=int(get("block_count", 0)), heads=heads,
        kv_heads=int(get("attention.head_count_kv", heads)),
        ffn=int(get("feed_forward_length", 0)),
        eps=float(get("attention.layer_norm_rms_epsilon", 1e-6)),
        rope_theta=float(get("rope.freq_base", 1_000_000.0)),
        tie_embeddings=("output.weight" not in infos and "lm_head.weight" not in infos),
    )
    if cfg.hidden != hidden:
        raise QwenDenseRunnerError(f"embedding width {hidden} differs from metadata width {cfg.hidden}")
    try:
        cfg.validate()
    except UniversalTransformerError as exc:
        raise QwenDenseRunnerError(str(exc)) from exc
    return cfg


def _aliases(infos: dict[str, Any], arch: str) -> dict[str, str]:
    """Return canonical UniversalTransformer GGUF names -> source tensor names."""
    canonical: dict[str, str] = {}
    for name in infos:
        if name == "model.embed_tokens.weight":
            canonical["token_embd.weight"] = name
        elif name == "model.norm.weight":
            canonical["output_norm.weight"] = name
        elif name == "lm_head.weight":
            canonical["output.weight"] = name
        elif name.startswith("model.layers."):
            parts = name.split(".")
            if len(parts) >= 4 and parts[2].isdigit():
                layer = parts[2]
                tail = ".".join(parts[3:])
                table = {
                    "input_layernorm.weight": "attn_norm.weight",
                    "post_attention_layernorm.weight": "ffn_norm.weight",
                    "self_attn.q_proj.weight": "attn_q.weight",
                    "self_attn.q_proj.bias": "attn_q.bias",
                    "self_attn.k_proj.weight": "attn_k.weight",
                    "self_attn.k_proj.bias": "attn_k.bias",
                    "self_attn.v_proj.weight": "attn_v.weight",
                    "self_attn.v_proj.bias": "attn_v.bias",
                    "self_attn.o_proj.weight": "attn_output.weight",
                    "mlp.gate_proj.weight": "ffn_gate.weight",
                    "mlp.up_proj.weight": "ffn_up.weight",
                    "mlp.down_proj.weight": "ffn_down.weight",
                }
                if tail in table:
                    canonical[f"blk.{layer}.{table[tail]}"] = name
        elif name.startswith("blk."):
            canonical[name] = name
    return canonical


class QwenDenseRunner:
    """Run next-token inference from a dense Qwen2-family GGUF model.

    ``device`` accepts ``cpu``, ``cuda:0`` or ``cuda:1``. Architecture aliases
    are accepted only when their tensors match the registered dense Qwen2
    decoder layout; incompatible Qwen3/3.5 variants produce a clear error.
    """

    def __init__(self, gguf_path: str | Path, *, device: str | torch.device = "cuda:0",
                 arch: str | None = None) -> None:
        self.path = Path(gguf_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        wanted = torch.device(device)
        if wanted.type == "cuda" and not torch.cuda.is_available():
            raise QwenDenseRunnerError(f"requested {wanted} but CUDA is unavailable")
        if wanted.type not in {"cpu", "cuda"}:
            raise QwenDenseRunnerError("device must be cpu or cuda:N")
        self.device = wanted
        self._source = GgufTensorSource(self.path, packed_quants=True)
        self._closed = False
        try:
            meta = self._source.metadata()
            raw_arch = str(arch or meta.get("general.architecture", "")).lower()
            if raw_arch not in QWEN_DENSE_ARCHES:
                raise QwenDenseRunnerError(f"unsupported dense Qwen architecture {raw_arch!r}")
            self.arch = raw_arch
            infos = {item.name: item for item in self._source.list_tensors()}
            cfg = _config(meta, infos, raw_arch)
            names = _aliases(infos, raw_arch)
            qwen_spec = get_architecture("qwen2")
            required = ["token_embd.weight", "output_norm.weight"]
            if not cfg.tie_embeddings:
                required.append("output.weight")
            for layer in range(cfg.layers):
                required += [f"blk.{layer}.{suffix}" for suffix in (
                    "attn_norm.weight", "attn_q.weight", "attn_q.bias", "attn_k.weight",
                    "attn_k.bias", "attn_v.weight", "attn_v.bias", "attn_output.weight",
                    "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")]
            missing = [name for name in required if name not in names]
            if missing:
                raise QwenDenseRunnerError(
                    f"{raw_arch} GGUF does not match dense Qwen2 tensor layout; missing: {missing[:10]}")
            tensors = {canonical: _load_tensor(self._source, infos[source], "hf")
                       for canonical, source in names.items()}
            placement = Placement.uniform(cfg.layers, str(wanted))
            self.model = UniversalTransformer.from_tensors(
                tensors, cfg, arch=qwen_spec.name, rope_style="neox",
                placement=placement, container="gguf")
            self.model_architecture = qwen_spec.name
        except BaseException:
            self._source.close()
            self._closed = True
            raise

    @torch.no_grad()
    def logits(self, token_ids: list[int] | tuple[int, ...]) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("runner is closed")
        return self.model.forward(token_ids)

    @torch.no_grad()
    def generate(self, token_ids: list[int] | tuple[int, ...], max_new_tokens: int) -> list[int]:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        generated = list(token_ids)
        if not generated:
            raise ValueError("token_ids must not be empty")
        for _ in range(max_new_tokens):
            next_id = int(torch.argmax(self.logits(generated)[-1]).item())
            generated.append(next_id)
        return generated

    def close(self) -> None:
        if not self._closed:
            self._source.close()
            self._closed = True

    def __enter__(self) -> "QwenDenseRunner":
        if self._closed:
            raise RuntimeError("runner is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=str(_ROOT / "fixtures/golden_qwen2_tiny/model_f32.gguf"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ids", type=int, nargs="+", default=[1, 12, 34])
    parser.add_argument("--new-tokens", type=int, default=2)
    args = parser.parse_args(argv)
    with QwenDenseRunner(args.gguf, device=args.device) as runner:
        generated = runner.generate(args.ids, args.new_tokens)
        if len(generated) != len(args.ids) + args.new_tokens:
            raise RuntimeError("Qwen generation returned an unexpected token count")
        print(f"QWEN_DENSE_READY arch={runner.arch} layers={runner.model.cfg.layers} "
              f"device={runner.device} generated={generated}")
    print("SILICON-091 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
