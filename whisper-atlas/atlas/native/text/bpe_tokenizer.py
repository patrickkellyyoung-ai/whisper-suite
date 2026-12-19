"""Native GGUF byte-level BPE tokenizer (ATLAS3-081).

Builds the exact GPT-2-style byte-level BPE tokenizer (GPT-2, Qwen and
Llama-3 GGUF files all use ``tokenizer.ggml.model == "gpt2"``) straight from a
GGUF file's embedded vocabulary and merge rules. Pure Python: no external
inference runtime, no child processes, no network calls.

The byte-level BPE algorithm and GPT-2 pre-tokenizer live in
``atlas.tokenizer.bpe.BpeTokenizer``; this module is the GGUF entry point.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Union

from atlas.sources.gguf_source import TokenizerMetadata, extract_tokenizer_metadata
from atlas.tokenizer.bpe import BpeTokenizer, TokenizerError

BYTE_BPE_MODELS = ("gpt2",)


def tokenizer_from_metadata(
    source: Union[str, Mapping[str, Any], TokenizerMetadata],
    *,
    special_tokens: Iterable[str] = (),
    add_bos: bool = False,
    add_eos: bool = False,
    backend: str = "auto",
) -> BpeTokenizer:
    """Build a byte-level BPE tokenizer from a GGUF path, metadata mapping, or TokenizerMetadata."""
    meta = source if isinstance(source, TokenizerMetadata) else extract_tokenizer_metadata(source)
    if not meta.present or meta.tokens is None:
        raise TokenizerError("GGUF has no embedded tokenizer", cause="tokenizer.ggml.tokens is missing")
    if meta.model not in BYTE_BPE_MODELS:
        raise TokenizerError(
            "not a byte-level BPE tokenizer",
            cause=f"tokenizer.ggml.model={meta.model!r}; supported: {list(BYTE_BPE_MODELS)}",
        )
    if meta.merges is None:
        raise TokenizerError("byte-level BPE needs tokenizer.ggml.merges", cause="merges missing")
    return BpeTokenizer.from_tokenizer_metadata(
        meta,
        special_tokens=special_tokens,
        add_bos=add_bos,
        add_eos=add_eos,
        backend=backend,
    )


def encode(tok: BpeTokenizer, text: str) -> list:
    return tok.encode(text)


def decode(tok: BpeTokenizer, ids: Iterable[int]) -> str:
    return tok.decode(list(ids))
