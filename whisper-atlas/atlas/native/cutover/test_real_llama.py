"""End-to-end native ATLAS smoke for local Llama/Mistral GGUF models.

Use ``--model PATH`` for a real Llama-3 or Mistral GGUF. With no arguments,
the checked-in Q4_K Llama GGUF and its numerical golden oracle exercise the
same mmap -> native transformer -> greedy decode path without network access.
This tiny fixture validates the runner; it is not represented as a full-size
Llama-3 or Mistral checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "fixtures" / "golden_llama_q4k" / "model_q4_k.gguf"
DEFAULT_REFERENCE = DEFAULT_MODEL.parent / "reference_outputs.json"
PASS_TOKEN = "ATLAS3_167_R2_OK"


def run_smoke(model_path: str | Path, *, reference_path: str | Path | None = None,
              device: str = "cpu", token_count: int = 8) -> dict[str, Any]:
    """Load a local Llama-family GGUF and verify real forward/decode behavior."""
    from atlas.sources.gguf_source import GgufTensorSource
    from atlas.backends.universal_transformer import Placement, UniversalTransformer

    path = Path(model_path).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError(f"model must be an existing .gguf file: {path}")
    if device != "cpu" and not (device.startswith("cuda:") and torch.cuda.is_available()):
        raise ValueError(f"requested device is unavailable: {device}")
    if not 1 <= token_count <= 64:
        raise ValueError("token_count must be between 1 and 64")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    source = GgufTensorSource(path, packed_quants=True)
    try:
        metadata = source.metadata()
        architecture = str(metadata.get("general.architecture", "")).lower()
        if architecture not in {"llama", "mistral"}:
            raise ValueError(f"expected Llama/Mistral GGUF architecture, got {architecture!r}")
        engine = UniversalTransformer.from_source(source)
        if device != "cpu":
            engine = UniversalTransformer.from_source(
                source, placement=Placement.uniform(engine.cfg.layers, device))

        oracle = None
        ref_path = Path(reference_path).resolve() if reference_path else (
            DEFAULT_REFERENCE if path == DEFAULT_MODEL.resolve() else None)
        if ref_path is not None:
            oracle = json.loads(ref_path.read_text(encoding="utf-8"))
            prompt = [int(token) for token in oracle["prompt_ids"]]
        else:
            # GGUF models without an oracle use their own vocabulary when
            # available. Unknown tokenizers cannot be safely guessed.
            from atlas.tokenizer.universal import load_tokenizer
            tokenizer = load_tokenizer(path)
            prompt = list(tokenizer.encode("Hello. Reply with a short greeting."))
        if not prompt:
            raise ValueError("smoke prompt encoded to zero tokens")

        logits = engine.forward(prompt).detach().float().cpu()
        if logits.ndim != 2 or logits.shape[0] != len(prompt) or logits.shape[1] < 2:
            raise AssertionError(f"unexpected model logits shape {tuple(logits.shape)}")
        if not torch.isfinite(logits).all().item():
            raise AssertionError("model emitted NaN/Inf logits")
        repeated = engine.forward(prompt).detach().float().cpu()
        torch.testing.assert_close(logits, repeated, atol=1e-5, rtol=1e-5)

        oracle_max_abs = None
        if oracle is not None and oracle.get("logits"):
            expected = torch.tensor(oracle["logits"], dtype=logits.dtype)
            torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)
            oracle_max_abs = float((logits - expected).abs().max().item())

        generated = []
        ids = list(prompt)
        for _ in range(token_count):
            next_logits = engine.forward(ids)[-1].float()
            if not torch.isfinite(next_logits).all().item():
                raise AssertionError("generation emitted non-finite logits")
            token = int(torch.argmax(next_logits).item())
            generated.append(token)
            ids.append(token)
        second = []
        ids = list(prompt)
        for _ in range(token_count):
            token = int(torch.argmax(engine.forward(ids)[-1].float()).item())
            second.append(token)
            ids.append(token)
        if generated != second:
            raise AssertionError("greedy continuation is not deterministic")
        expected_tokens = oracle.get("expected_greedy_next_8") if oracle else None
        if expected_tokens is not None and token_count == 8 and generated != expected_tokens:
            raise AssertionError(f"greedy tokens differ from oracle: {generated}")
        after = hashlib.sha256(path.read_bytes()).hexdigest()
        if before != after:
            raise AssertionError("inference modified the source GGUF")
        return {
            "ok": True,
            "model": str(path),
            "model_sha256": before,
            "architecture": architecture,
            "device": device,
            "tensor_count": len(source.list_tensors()),
            "logits_shape": list(logits.shape),
            "logits_finite": True,
            "oracle_max_abs": oracle_max_abs,
            "greedy_tokens": generated,
            "deterministic": True,
            "source_unchanged": True,
        }
    finally:
        source.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="local Llama/Mistral GGUF; default is the checked-in Q4_K golden fixture")
    parser.add_argument("--reference", type=Path, default=None,
                        help="optional JSON oracle containing prompt_ids, logits and expected_greedy_next_8")
    parser.add_argument("--device", default="cpu", help="cpu or an available cuda:N device")
    parser.add_argument("--tokens", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        result = run_smoke(args.model, reference_path=args.reference,
                           device=args.device, token_count=args.tokens)
    except Exception as exc:
        print(f"ATLAS3_167_R2_FAIL: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(result, indent=2))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
