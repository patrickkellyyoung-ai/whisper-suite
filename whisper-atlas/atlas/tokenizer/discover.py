"""ATLAS-085: locate tokenizer assets beside a model, by reference, without copying.

``discover_tokenizer(model_path)`` looks next to the model (same directory only, never
parents or siblings of the directory) for

    tokenizer.json, tokenizer_config.json, special_tokens_map.json,
    tokenizer.model (SentencePiece), vocab.json + merges.txt (GPT-2 style BPE),
    chat_template.jinja

and, for a GGUF, whether the file embeds its own vocabulary
(``tokenizer.ggml.tokens``).  It returns paths and facts only: no asset is copied,
moved or rewritten, and no weight file is read beyond the GGUF metadata header.

Result ``source`` (first match wins):
    "hf_tokenizer_json"   tokenizer.json present and parses as a JSON object
    "gguf_embedded"       GGUF with tokenizer.ggml.tokens
    "bpe_files"           vocab.json + merges.txt
    "sentencepiece"       tokenizer.model
    "none"                nothing usable (``issues`` explains why)

Hostile layouts are handled, not trusted: an asset that is a link escaping the model
directory is refused (via ``source_monitor.validate_source_path``), a malformed JSON asset
is reported in ``issues`` rather than raised, and discovery never raises for a bad path.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.source_monitor import SafetyStatus, validate_source_path  # noqa: E402

PASS_TOKEN = "ATLAS_085_TOKENIZER_DISCOVER_PASS"
GGUF_TOKENS_KEY = "tokenizer.ggml.tokens"
_MAX_JSON_BYTES = 256 * 1024 * 1024

_ASSETS = {
    "tokenizer_json": "tokenizer.json",
    "tokenizer_config": "tokenizer_config.json",
    "special_tokens_map": "special_tokens_map.json",
    "sentencepiece_model": "tokenizer.model",
    "vocab_json": "vocab.json",
    "merges_txt": "merges.txt",
    "chat_template_jinja": "chat_template.jinja",
}


@dataclass
class TokenizerAssets:
    source: str = "none"
    model_dir: str = ""
    model_file: Optional[str] = None
    tokenizer_json: Optional[str] = None
    tokenizer_config: Optional[str] = None
    special_tokens_map: Optional[str] = None
    sentencepiece_model: Optional[str] = None
    vocab_json: Optional[str] = None
    merges_txt: Optional[str] = None
    chat_template_jinja: Optional[str] = None
    gguf_embedded: bool = False
    gguf_token_count: int = 0
    issues: list = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.source != "none"

    def paths(self) -> list:
        return [getattr(self, k) for k in _ASSETS if getattr(self, k)]

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["found"] = self.found
        return d


def _safe_asset(directory: Path, name: str, issues: list) -> Optional[str]:
    p = directory / name
    if not os.path.lexists(p):
        return None
    res = validate_source_path(p, [directory])
    if res.status is SafetyStatus.SAFE and p.is_file():
        return str(res.resolved)
    why = res.reason if res.status is not SafetyStatus.SAFE else "not a regular file"
    issues.append(f"{name}: ignored ({res.status.value}: {why})")
    return None


def _json_object_ok(path: str, name: str, issues: list) -> bool:
    try:
        if os.path.getsize(path) > _MAX_JSON_BYTES:
            issues.append(f"{name}: larger than {_MAX_JSON_BYTES} bytes, not parsed")
            return False
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        issues.append(f"{name}: unreadable JSON ({exc})")
        return False
    if not isinstance(data, dict):
        issues.append(f"{name}: top level is not a JSON object")
        return False
    return True


def _gguf_vocab(path: Path, issues: list) -> int:
    """Number of embedded tokens, 0 when absent.  Only the GGUF header is parsed."""
    from atlas.errors import AtlasError
    from atlas.sources.gguf_source import GgufTensorSource
    try:
        src = GgufTensorSource(path)
    except (AtlasError, OSError, ValueError, IndexError, KeyError) as exc:
        issues.append(f"{path.name}: GGUF unreadable ({type(exc).__name__})")
        return 0
    try:
        toks = src.metadata().get(GGUF_TOKENS_KEY)
    finally:
        src.close()
    return len(toks) if isinstance(toks, (list, tuple)) else 0


def discover_tokenizer(model_path) -> TokenizerAssets:
    """Find tokenizer assets for ``model_path`` (a file, or a model directory)."""
    out = TokenizerAssets()
    try:
        p = Path(model_path)
    except TypeError:
        out.issues.append(f"not a path: {model_path!r}")
        return out
    if not p.exists():
        out.issues.append(f"model path not found: {p}")
        return out
    directory = p if p.is_dir() else p.parent
    out.model_dir = str(directory.resolve())
    out.model_file = str(p.resolve()) if p.is_file() else None

    for attr, name in _ASSETS.items():
        setattr(out, attr, _safe_asset(directory, name, out.issues))

    if out.tokenizer_json and not _json_object_ok(out.tokenizer_json, "tokenizer.json", out.issues):
        out.tokenizer_json = None
    if out.tokenizer_config and not _json_object_ok(out.tokenizer_config, "tokenizer_config.json", out.issues):
        out.tokenizer_config = None
    if out.special_tokens_map and not _json_object_ok(out.special_tokens_map, "special_tokens_map.json", out.issues):
        out.special_tokens_map = None

    gguf_files = [p] if p.is_file() and p.suffix.lower() == ".gguf" else []
    if p.is_dir():
        gguf_files = sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() == ".gguf")
    if len(gguf_files) == 1 or (p.is_file() and gguf_files):
        n = _gguf_vocab(gguf_files[0], out.issues)
        out.gguf_embedded, out.gguf_token_count = n > 0, n

    if out.tokenizer_json:
        out.source = "hf_tokenizer_json"
    elif out.gguf_embedded:
        out.source = "gguf_embedded"
    elif out.vocab_json and out.merges_txt:
        out.source = "bpe_files"
    elif out.sentencepiece_model:
        out.source = "sentencepiece"
    else:
        out.issues.append("no usable tokenizer assets found beside the model")
    return out


def main(argv: Optional[list] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        res = discover_tokenizer(args[0])
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.found else 1
    import shutil
    import tempfile
    fx = _ROOT / "fixtures" / "golden_llama_tiny"
    golden = discover_tokenizer(fx / "single_safetensors")
    print(f"golden fixture (no tokenizer shipped): source={golden.source} found={golden.found}")
    assert golden.source == "none" and golden.issues
    tmp = Path(tempfile.mkdtemp(prefix="atlas085_"))
    try:
        (tmp / "model.safetensors").write_bytes(b"\x00" * 8)
        (tmp / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}}}))
        (tmp / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}))
        res = discover_tokenizer(tmp / "model.safetensors")
        print(f"sibling assets: source={res.source} tokenizer.json={Path(res.tokenizer_json).name} "
              f"config={Path(res.tokenizer_config).name}")
        assert res.source == "hf_tokenizer_json" and res.tokenizer_config
        assert sorted(os.listdir(tmp)) == ["model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
