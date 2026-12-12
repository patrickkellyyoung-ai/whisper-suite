"""ATLAS-091: Tokenizer determinism & corpus parity test."""

from __future__ import annotations

import sys
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CORPUS = [
    # ASCII
    "The quick brown fox jumps over the lazy dog.",
    "Whisper ATLAS zero-copy inference engine.",
    # Code
    "def forward(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:\n    return x @ w.T",
    "for i in range(0, 128, 32): assert i % 32 == 0",
    # JSON
    '{"model_type": "llama", "hidden_size": 256, "num_attention_heads": 4, "vocab_size": 512}',
    '{"tensors": [{"name": "blk.0.attn_q.weight", "dtype": "F32", "shape": [256, 256]}]}',
    # Unicode
    "Café résumé naïve — 日本語テスト 🚀🔥",
    "α + β = γ; ∑_{i=1}^n x_i ≤ ∞",
]


def _build_reference_bpe() -> Tokenizer:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        special_tokens=["<unk>", "<s>", "</s>"],
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def main() -> int:
    ref_tok = _build_reference_bpe()
    # Serialize and reload to verify deterministic serialization parity
    reloaded_tok = Tokenizer.from_str(ref_tok.to_str())

    for idx, sample in enumerate(CORPUS):
        enc_a = ref_tok.encode(sample).ids
        enc_b = ref_tok.encode(sample).ids
        enc_reloaded = reloaded_tok.encode(sample).ids

        assert enc_a == enc_b, f"Non-deterministic encoding on sample {idx}"
        assert enc_a == enc_reloaded, f"Reloaded tokenizer parity mismatch on sample {idx}"
        assert len(enc_a) > 0, f"Empty encoding on sample {idx}"

        decoded = reloaded_tok.decode(enc_reloaded)
        assert decoded == sample, f"Roundtrip mismatch on sample {idx}: {decoded!r} != {sample!r}"

    print(f"ATLAS-091 PASS: 100% exact token ID parity & determinism across {len(CORPUS)} ASCII/code/JSON/Unicode samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
