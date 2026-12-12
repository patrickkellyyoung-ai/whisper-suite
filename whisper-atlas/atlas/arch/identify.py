"""Architecture identifier from GGUF & HF config metadata (ATLAS-080).

Names the model architecture (``llama``, ``qwen2``, ``mistral``, ``gemma`` ...) strictly
from metadata *content*:

    GGUF         ``general.architecture`` key
    HF config    ``model_type`` (cross-checked against ``architectures[0]``)

It never looks at a file name, a directory name, tensor names or key prefixes, and it never
guesses: anything unrecognised, absent, malformed, or self-contradictory identifies as
``None`` (``UNKNOWN``) with a human-readable reason.

Accepted inputs: a metadata mapping, any object with ``.metadata()`` (the TensorSources),
a path to a GGUF file, a path to a config JSON, or a model directory holding ``config.json``.

Pass token on self-test: ATLAS-080 PASS
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

UNKNOWN: Optional[str] = None

# Canonical architectures this identifier will name.
KNOWN_ARCHITECTURES = frozenset(
    {
        "llama", "qwen2", "qwen3", "mistral", "mixtral", "gemma", "gemma2", "gemma3",
        "phi2", "phi3", "falcon", "gpt2", "gptneox", "starcoder2", "deepseek2", "mamba",
    }
)

# Spelling variants seen in GGUF `general.architecture` / HF `model_type`.
_TYPE_ALIASES = {
    "gpt_neox": "gptneox", "gpt-neox": "gptneox", "gptneox": "gptneox",
    "deepseek_v2": "deepseek2", "deepseek-v2": "deepseek2", "deepseek2": "deepseek2",
    "phi": "phi2", "phi-msft": "phi2",
}

# HF `architectures[0]` class name -> canonical architecture.
_CLASS_NAMES = {
    "LlamaForCausalLM": "llama",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "MistralForCausalLM": "mistral",
    "MixtralForCausalLM": "mixtral",
    "GemmaForCausalLM": "gemma",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3",
    "PhiForCausalLM": "phi2",
    "Phi3ForCausalLM": "phi3",
    "FalconForCausalLM": "falcon",
    "GPT2LMHeadModel": "gpt2",
    "GPTNeoXForCausalLM": "gptneox",
    "Starcoder2ForCausalLM": "starcoder2",
    "DeepseekV2ForCausalLM": "deepseek2",
    "MambaForCausalLM": "mamba",
}

GGUF_MAGIC = b"GGUF"
_MAX_JSON_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Identification:
    arch: Optional[str]      # canonical name, or None (UNKNOWN)
    source: str              # "gguf" | "hf_config" | "none"
    evidence: str            # the metadata key(s)/value(s) the answer rests on
    reason: str              # why it is known / why it is UNKNOWN

    @property
    def known(self) -> bool:
        return self.arch is not None


def _unknown(reason: str, source: str = "none", evidence: str = "") -> Identification:
    return Identification(UNKNOWN, source, evidence, reason)


def _canon(raw: Any) -> Optional[str]:
    """Canonical architecture for a declared type string, else None."""
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower()
    key = _TYPE_ALIASES.get(key, key)
    return key if key in KNOWN_ARCHITECTURES else None


def _from_gguf(meta: Mapping[str, Any]) -> Identification:
    raw = meta.get("general.architecture")
    if not isinstance(raw, str) or not raw.strip():
        return _unknown("general.architecture missing or not a string", "gguf")
    arch = _canon(raw)
    if arch is None:
        return _unknown(f"unrecognised general.architecture {raw!r}", "gguf", f"general.architecture={raw!r}")
    return Identification(arch, "gguf", f"general.architecture={raw!r}", "declared by GGUF metadata")


def _from_hf(cfg: Mapping[str, Any]) -> Identification:
    mt = cfg.get("model_type")
    archs = cfg.get("architectures")
    cls = archs[0] if isinstance(archs, list) and archs and isinstance(archs[0], str) else None
    by_type = _canon(mt) if mt is not None else None
    by_class = _CLASS_NAMES.get(cls) if cls is not None else None

    if mt is not None and by_type is None and by_class is None:
        return _unknown(f"unrecognised model_type {mt!r}", "hf_config", f"model_type={mt!r}")
    if by_type and by_class and by_type != by_class:
        return _unknown(
            f"conflict: model_type {mt!r} says {by_type} but architectures[0] {cls!r} says {by_class}",
            "hf_config", f"model_type={mt!r}; architectures[0]={cls!r}",
        )
    if by_type is None and mt is not None:  # model_type present but unknown while class is known
        return _unknown(f"model_type {mt!r} is not recognised (class {cls!r} not trusted alone)", "hf_config", f"model_type={mt!r}")
    arch = by_type or by_class
    if arch is None:
        return _unknown("no model_type or recognised architectures[0]", "hf_config")
    evidence = f"model_type={mt!r}" if by_type else f"architectures[0]={cls!r}"
    return Identification(arch, "hf_config", evidence, "declared by HF config")


def _identify_mapping(meta: Mapping[str, Any]) -> Identification:
    if "general.architecture" in meta:
        return _from_gguf(meta)
    if isinstance(meta.get("config"), Mapping):  # TensorSource.metadata() wrapping a config
        return _from_hf(meta["config"])
    if "model_type" in meta or "architectures" in meta:
        return _from_hf(meta)
    return _unknown("metadata carries neither general.architecture nor model_type/architectures")


class _Cursor:
    def __init__(self, f) -> None:
        self.f = f

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF metadata")
        return b

    def u(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.u("<Q")
        if n > 1 << 24:
            raise ValueError("implausible string length")
        return self.take(n).decode("utf-8", "replace")


_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _value(c: _Cursor, t: int, depth: int = 0):
    if t in _SCALARS:
        return c.u(_SCALARS[t])
    if t == 8:
        return c.string()
    if t == 9:
        if depth > 1:
            raise ValueError("nested arrays too deep")
        et, n = c.u("<I"), c.u("<Q")
        if n > 1 << 26:
            raise ValueError("implausible array length")
        for _ in range(n):
            _value(c, et, depth + 1)
        return None  # array contents are irrelevant to identification
    raise ValueError(f"unknown metadata value type {t}")


def _read_gguf_kv(path: Path) -> dict:
    """Metadata key/values only (stops before tensor info); no tensor bytes are touched."""
    with path.open("rb") as f:
        c = _Cursor(f)
        if c.take(4) != GGUF_MAGIC:
            raise ValueError("bad magic")
        version = c.u("<I")
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        c.u("<Q")
        kv_count = c.u("<Q")
        if kv_count > 1 << 20:
            raise ValueError("implausible metadata count")
        out: dict = {}
        for _ in range(kv_count):
            k = c.string()
            out[k] = _value(c, c.u("<I"))
        return out


def _identify_path(p: Path) -> Identification:
    if not p.exists():
        raise FileNotFoundError(f"no such path: {p}")
    if p.is_dir():
        cfg = p / "config.json"
        if not cfg.is_file():
            return _unknown("directory has no config.json")
        p = cfg
    with p.open("rb") as f:
        head = f.read(4)
    if head == GGUF_MAGIC:
        try:
            return _from_gguf(_read_gguf_kv(p))
        except (ValueError, struct.error, OSError) as exc:
            return _unknown(f"GGUF metadata unreadable ({exc})", "gguf")
    if p.stat().st_size > _MAX_JSON_BYTES:
        return _unknown("file is neither GGUF nor a plausible config JSON")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _unknown("file is neither GGUF nor valid JSON")
    if not isinstance(data, dict):
        return _unknown("JSON top level is not an object", "hf_config")
    return _identify_mapping(data)


def identify(source: Any) -> Identification:
    """Identify the architecture of a metadata mapping, TensorSource, or path."""
    if isinstance(source, Mapping):
        return _identify_mapping(source)
    if isinstance(source, (str, os.PathLike)):
        return _identify_path(Path(source))
    meta = getattr(source, "metadata", None)
    if callable(meta):
        m = meta()
        if isinstance(m, Mapping):
            return _identify_mapping(m)
    raise TypeError("source must be a mapping, a path, or an object with .metadata()")


def identify_architecture(source: Any) -> Optional[str]:
    """Canonical architecture name, or None (UNKNOWN) - never a guess."""
    return identify(source).arch


# ----------------------------------------------------------------------------- self-test


def _kv_string(k: str, v: str) -> bytes:
    def s(x: str) -> bytes:
        r = x.encode()
        return struct.pack("<Q", len(r)) + r
    return s(k) + struct.pack("<I", 8) + s(v)


def _tiny_gguf(path: Path, kvs: list[tuple[str, str]], extra_array: bool = False) -> None:
    body = b"".join(_kv_string(k, v) for k, v in kvs)
    count = len(kvs)
    if extra_array:  # u32 array key to prove arrays are skipped correctly
        k = b"tokenizer.test"
        body += struct.pack("<Q", len(k)) + k + struct.pack("<I", 9) + struct.pack("<I", 4) + struct.pack("<Q", 3) + struct.pack("<III", 1, 2, 3)
        count += 1
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, count) + body)


def _selftest() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    # --- mapping inputs --------------------------------------------------------
    for arch in sorted(KNOWN_ARCHITECTURES):
        if identify_architecture({"general.architecture": arch}) != arch:
            check(f"GGUF {arch}", False)
            break
    else:
        check(f"all {len(KNOWN_ARCHITECTURES)} known GGUF architectures identified", True)
    check("llama/qwen2/mistral/gemma from HF model_type",
          [identify_architecture({"model_type": t}) for t in ("llama", "qwen2", "mistral", "gemma")] == ["llama", "qwen2", "mistral", "gemma"])
    check("case and whitespace tolerated", identify_architecture({"general.architecture": "  Qwen2 "}) == "qwen2")
    check("aliases gpt_neox/deepseek_v2/phi", [identify_architecture({"model_type": t}) for t in ("gpt_neox", "deepseek_v2", "phi")] == ["gptneox", "deepseek2", "phi2"])
    check("class name used only when model_type absent", identify_architecture({"architectures": ["MistralForCausalLM"]}) == "mistral")
    check("model_type + matching class agree", identify_architecture({"model_type": "gemma", "architectures": ["GemmaForCausalLM"]}) == "gemma")

    # --- UNKNOWN, never a guess ----------------------------------------------------
    unknowns = {
        "unknown arch string": {"general.architecture": "rwkv99"},
        "unknown model_type": {"model_type": "totally_new"},
        "unknown type with known class": {"model_type": "totally_new", "architectures": ["LlamaForCausalLM"]},
        "unknown class only": {"architectures": ["FooForCausalLM"]},
        "conflicting type vs class": {"model_type": "llama", "architectures": ["Qwen2ForCausalLM"]},
        "empty mapping": {},
        "empty string": {"general.architecture": ""},
        "non-string arch": {"general.architecture": 7},
        "None model_type": {"model_type": None},
        "list model_type": {"model_type": ["llama"]},
        "llama-looking keys without declaration": {"llama.block_count": 2, "llama.embedding_length": 64, "general.name": "llama-7b"},
        "tensor-name hints are not evidence": {"tensor_names": ["model.layers.0.self_attn.q_proj.weight"]},
        "substring is not a match": {"general.architecture": "llama-custom-fork"},
    }
    bad = [n for n, m in unknowns.items() if identify_architecture(m) is not None]
    check(f"{len(unknowns)} unknown/ambiguous inputs all identify as None", not bad)
    if bad:
        print("     guessed:", bad)
    r = identify({"model_type": "llama", "architectures": ["Qwen2ForCausalLM"]})
    check("conflict carries an explanatory reason", r.arch is None and "conflict" in r.reason and "qwen2" in r.reason)
    check("UNKNOWN constant is None", UNKNOWN is None)

    # --- paths: content only, never filenames -----------------------------------------------
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        root = Path(t)
        _tiny_gguf(root / "llama-3-8b-instruct.gguf", [("general.architecture", "qwen2"), ("general.name", "llama-lookalike")], extra_array=True)
        _tiny_gguf(root / "model.bin", [("general.architecture", "mistral")])
        _tiny_gguf(root / "mystery.gguf", [("general.architecture", "mystery-arch")])
        _tiny_gguf(root / "noarch.gguf", [("general.name", "qwen2-7b")])
        (root / "gemma-config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        (root / "notes.txt").write_text("this is a llama qwen2 mistral gemma note", encoding="utf-8")
        (root / "trunc.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 5) + b"\x01")
        (root / "list.json").write_text("[1,2,3]", encoding="utf-8")
        check("GGUF named 'llama-3-8b' declaring qwen2 -> qwen2 (name ignored)", identify_architecture(root / "llama-3-8b-instruct.gguf") == "qwen2")
        check("GGUF with arbitrary extension identified by content", identify_architecture(root / "model.bin") == "mistral")
        check("GGUF with unknown arch -> None", identify_architecture(root / "mystery.gguf") is None)
        check("GGUF lacking general.architecture -> None despite 'qwen2' in general.name", identify_architecture(root / "noarch.gguf") is None)
        check("config named 'gemma-config.json' declaring llama -> llama", identify_architecture(root / "gemma-config.json") == "llama")
        check("text file mentioning arch names -> None", identify_architecture(root / "notes.txt") is None)
        check("truncated GGUF -> None with reason", (lambda i: i.arch is None and "unreadable" in i.reason)(identify(root / "trunc.gguf")))
        check("non-object JSON -> None", identify_architecture(root / "list.json") is None)
        d = root / "gemma-7b-folder"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}), encoding="utf-8")
        check("directory named 'gemma-7b-folder' holding qwen2 config -> qwen2", identify_architecture(d) == "qwen2")
        (root / "emptydir").mkdir()
        check("directory without config -> None", identify_architecture(root / "emptydir") is None)
        try:
            identify_architecture(root / "absent.gguf")
            check("missing path raises FileNotFoundError", False)
        except FileNotFoundError:
            check("missing path raises FileNotFoundError", True)
    try:
        identify_architecture(12345)
        check("wrong type raises TypeError", False)
    except TypeError:
        check("wrong type raises TypeError", True)

    # --- real golden fixtures ----------------------------------------------------------------
    fx = Path(__file__).resolve().parents[2] / "fixtures"
    ll, qw = fx / "golden_llama_tiny", fx / "golden_qwen2_tiny"
    if ll.is_dir() and qw.is_dir():
        check("golden llama GGUF (f32) -> llama", identify_architecture(ll / "model_f32.gguf") == "llama")
        check("golden llama GGUF (q8) -> llama", identify_architecture(ll / "model_q8_0.gguf") == "llama")
        check("golden qwen2 GGUF -> qwen2", identify_architecture(qw / "model_f32.gguf") == "qwen2")
        check("golden llama sharded dir config -> llama", identify_architecture(ll / "sharded_safetensors") == "llama")
        check("golden qwen2 safetensors dir config -> qwen2", identify_architecture(qw / "single_safetensors") == "qwen2")
        i = identify(qw / "single_safetensors" / "config.json")
        check("evidence names the deciding key", i.source == "hf_config" and "model_type='qwen2'" in i.evidence)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from atlas.sources.gguf_source import GgufTensorSource
            with GgufTensorSource(qw / "model_f32.gguf") as src:
                check("GgufTensorSource object -> qwen2", identify_architecture(src) == "qwen2")
        except ImportError as exc:
            check(f"GgufTensorSource importable ({exc})", False)
    else:
        check("golden fixtures present", False)

    if failures:
        print(f"ATLAS-080 FAIL: {failures}")
        return 1
    print("ATLAS-080 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
