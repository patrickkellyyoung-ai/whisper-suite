"""Pure-Silicon decoder-only GGUF runner for Llama, Mistral and Devstral.

The model is loaded from mmap-backed GGUF tensors and evaluated by ATLAS's
native universal transformer on CPU or CUDA. It supports the shared dense
decoder tensor layout, grouped-query attention, RoPE, RMSNorm and SwiGLU. No
llama.cpp process, binary or runtime is used.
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
    ModelConfig, Placement, UniversalTransformer, UniversalTransformerError,
    _load_tensor, get_architecture,
)
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

ARCH_ALIASES = {
    "llama": "llama", "mistral": "mistral", "devstral": "mistral",
}


class LlamaRunnerError(ValueError):
    """Unsupported model layout or inference input."""


def _canonical_names(names: set[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    simple = {"model.embed_tokens.weight": "token_embd.weight",
              "model.norm.weight": "output_norm.weight",
              "lm_head.weight": "output.weight"}
    layer_names = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    for name in names:
        if name in simple:
            mapping[simple[name]] = name
        elif name in {"token_embd.weight", "output_norm.weight", "output.weight"}:
            mapping[name] = name
        elif name.startswith("model.layers."):
            parts = name.split(".")
            if len(parts) >= 4 and parts[2].isdigit():
                suffix = ".".join(parts[3:])
                if suffix in layer_names:
                    mapping[f"blk.{parts[2]}.{layer_names[suffix]}"] = name
        elif name.startswith("blk."):
            mapping[name] = name
    return mapping


class LlamaGgufRunner:
    """Load and run a compatible dense Llama/Mistral/Devstral GGUF decoder."""

    def __init__(self, gguf_path: str | Path, *, device: str | torch.device = "cuda:0",
                 arch: str | None = None) -> None:
        self.path = Path(gguf_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        raw_device = torch.device(device)
        if raw_device.type not in {"cpu", "cuda"}:
            raise LlamaRunnerError("device must be cpu or cuda:N")
        if raw_device.type == "cuda" and not torch.cuda.is_available():
            raise LlamaRunnerError(f"requested {raw_device} but CUDA is unavailable")
        self.device = raw_device
        self._source = GgufTensorSource(self.path, packed_quants=True)
        self._closed = False
        try:
            metadata = self._source.metadata()
            raw_arch = str(arch or metadata.get("general.architecture", "")).lower()
            if raw_arch not in ARCH_ALIASES:
                raise LlamaRunnerError(f"unsupported architecture {raw_arch!r}; expected llama, mistral, or devstral")
            self.arch = raw_arch
            prefix = str(metadata.get("general.architecture", raw_arch))
            tensor_info = {info.name: info for info in self._source.list_tensors()}
            embedded = tensor_info.get("token_embd.weight") or tensor_info.get("model.embed_tokens.weight")
            if embedded is None or len(embedded.shape) != 2:
                raise LlamaRunnerError("GGUF has no rank-2 token embedding")
            vocab, width = map(int, embedded.shape)
            heads = int(metadata.get(f"{prefix}.attention.head_count", 0))
            self.config = ModelConfig(
                arch=ARCH_ALIASES[raw_arch], vocab=vocab,
                hidden=int(metadata.get(f"{prefix}.embedding_length", width)),
                layers=int(metadata.get(f"{prefix}.block_count", 0)), heads=heads,
                kv_heads=int(metadata.get(f"{prefix}.attention.head_count_kv", heads)),
                ffn=int(metadata.get(f"{prefix}.feed_forward_length", 0)),
                eps=float(metadata.get(f"{prefix}.attention.layer_norm_rms_epsilon", 1e-5)),
                rope_theta=float(metadata.get(f"{prefix}.rope.freq_base", 10000.0)),
                tie_embeddings=("output.weight" not in tensor_info and "lm_head.weight" not in tensor_info),
            )
            if self.config.hidden != width:
                raise LlamaRunnerError("GGUF embedding width disagrees with metadata")
            try:
                self.config.validate()
            except UniversalTransformerError as exc:
                raise LlamaRunnerError(str(exc)) from exc
            names = _canonical_names(set(tensor_info))
            needed = ["token_embd.weight", "output_norm.weight"]
            if not self.config.tie_embeddings:
                needed.append("output.weight")
            for layer in range(self.config.layers):
                needed.extend(f"blk.{layer}.{suffix}" for suffix in (
                    "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                    "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
                    "ffn_down.weight"))
            missing = [name for name in needed if name not in names]
            if missing:
                raise LlamaRunnerError(f"{raw_arch} dense decoder tensors missing: {missing[:10]}")
            tensors = {}
            for canonical, source in names.items():
                native_gguf_name = (source.startswith("blk.") or source in {
                    "token_embd.weight", "output_norm.weight", "output.weight"})
                tensors[canonical] = _load_tensor(self._source, tensor_info[source],
                                                  "gguf" if native_gguf_name else "hf")
            self.model = UniversalTransformer.from_tensors(
                tensors, self.config, arch=ARCH_ALIASES[raw_arch],
                rope_style=get_architecture(ARCH_ALIASES[raw_arch]).rope_gguf,
                placement=Placement.uniform(self.config.layers, str(self.device)), container="gguf")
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
    def generate(self, prompt: list[int] | tuple[int, ...], max_new_tokens: int) -> list[int]:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        ids = list(prompt)
        if not ids:
            raise ValueError("prompt must not be empty")
        for _ in range(max_new_tokens):
            ids.append(int(torch.argmax(self.logits(ids)[-1]).item()))
        return ids

    def close(self) -> None:
        if not self._closed:
            self._source.close()
            self._closed = True

    def __enter__(self) -> "LlamaGgufRunner":
        if self._closed:
            raise RuntimeError("runner is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="?", default=str(_ROOT / "fixtures/golden_llama_tiny/model_f32.gguf"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ids", type=int, nargs="+", default=[1, 12, 34])
    parser.add_argument("--new-tokens", type=int, default=2)
    args = parser.parse_args(argv)
    with LlamaGgufRunner(args.gguf, device=args.device) as runner:
        generated = runner.generate(args.ids, args.new_tokens)
        print(f"LLAMA_READY arch={runner.arch} layers={runner.config.layers} "
              f"device={runner.device} generated={generated}")
    print("SILICON-090 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
