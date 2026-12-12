"""Qwen2-family architecture plugin (ATLAS-082).

Qwen2 differs from Llama in three ways that this plugin makes explicit:

* attention q/k/v projections carry BIASES (``q_proj.bias`` / ``k_proj.bias`` /
  ``v_proj.bias``); ``o_proj`` has none. A checkpoint without them is not Qwen2.
* optional sliding-window attention, described by ``use_sliding_window``,
  ``sliding_window`` and ``max_window_layers`` (HF) or ``qwen2.attention.sliding_window``
  (GGUF); layer ``i`` uses the window when ``i >= max_window_layers`` (HF semantics).
* GQA: ``num_key_value_heads`` may be smaller than ``num_attention_heads``.

``Qwen2Architecture.validate(source)`` climbs ``CompatibilityLevel`` only as far as the
evidence allows: PARSED -> ARCHITECTURE_RECOGNIZED (identified as qwen2 from metadata) ->
TENSORS_SUPPORTED (valid config, every required tensor present with the exact shape and a
supported dtype, QKV biases included). Every failure is listed in ``reasons``.

Pass token on self-test: ATLAS-082 PASS
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.arch.identify import identify  # noqa: E402
from atlas.interfaces import (  # noqa: E402
    CompatibilityLevel,
    CompatibilityReport,
    ModelArchitecture,
    TensorInfo,
    TensorSource,
)
from atlas.sources.name_map import HF, from_logical, to_logical  # noqa: E402

ARCH = "qwen2"
FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})
WEIGHT_DTYPES = FLOAT_DTYPES | {"I8", "Q8_0", "Q4_0"}
_REQUIRED_CFG_INTS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings")


class Qwen2ConfigError(ValueError):
    """Config is unusable; ``problems`` lists every defect found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Qwen2Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    max_position_embeddings: int
    vocab_size: Optional[int]
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    use_sliding_window: bool
    sliding_window: Optional[int]
    max_window_layers: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def sliding_window_layers(self) -> list[int]:
        """Indices of layers that use the sliding window (HF: layer >= max_window_layers)."""
        if not self.use_sliding_window or not self.sliding_window:
            return []
        return [i for i in range(self.num_hidden_layers) if i >= self.max_window_layers]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_config(raw: Mapping[str, Any], *, vocab_hint: Optional[int] = None, tie_hint: Optional[bool] = None) -> Qwen2Config:
    """Validate a canonical/HF-style mapping into a Qwen2Config or raise Qwen2ConfigError."""
    problems: list[str] = []
    for key in _REQUIRED_CFG_INTS:
        v = raw.get(key)
        if v is None:
            problems.append(f"missing required config key {key!r}")
        elif not _is_int(v) or v <= 0:
            problems.append(f"{key} must be a positive integer, got {v!r}")
    if problems:
        raise Qwen2ConfigError(problems)

    hidden, layers, heads = raw["hidden_size"], raw["num_hidden_layers"], raw["num_attention_heads"]
    kv = raw.get("num_key_value_heads", heads)
    if not _is_int(kv) or kv <= 0:
        problems.append(f"num_key_value_heads must be a positive integer, got {kv!r}")
    else:
        if kv > heads:
            problems.append(f"num_key_value_heads {kv} exceeds num_attention_heads {heads}")
        elif heads % kv != 0:
            problems.append(f"num_attention_heads {heads} is not a multiple of num_key_value_heads {kv} (GQA)")
    if hidden % heads != 0:
        problems.append(f"hidden_size {hidden} is not divisible by num_attention_heads {heads}")
    elif (hidden // heads) % 2 != 0:
        problems.append(f"head_dim {hidden // heads} must be even for RoPE")

    eps = raw.get("rms_norm_eps", 1e-6)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0 < eps < 1:
        problems.append(f"rms_norm_eps must be in (0, 1), got {eps!r}")
    theta = raw.get("rope_theta", 10000.0)
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or theta <= 0:
        problems.append(f"rope_theta must be positive, got {theta!r}")

    vocab = raw.get("vocab_size", vocab_hint)
    if vocab is not None and (not _is_int(vocab) or vocab <= 0):
        problems.append(f"vocab_size must be a positive integer, got {vocab!r}")

    tie = raw.get("tie_word_embeddings", tie_hint if tie_hint is not None else False)
    if not isinstance(tie, bool):
        problems.append(f"tie_word_embeddings must be a boolean, got {tie!r}")

    use_sw = raw.get("use_sliding_window", False)
    window = raw.get("sliding_window")
    mwl = raw.get("max_window_layers", 0)
    if not isinstance(use_sw, bool):
        problems.append(f"use_sliding_window must be a boolean, got {use_sw!r}")
    if window is not None and (not _is_int(window) or window <= 0):
        problems.append(f"sliding_window must be a positive integer, got {window!r}")
    elif use_sw is True:
        if window is None:
            problems.append("use_sliding_window is true but sliding_window is not set")
        elif window > raw["max_position_embeddings"]:
            problems.append(f"sliding_window {window} exceeds max_position_embeddings {raw['max_position_embeddings']}")
    if not _is_int(mwl) or not 0 <= mwl <= layers:
        problems.append(f"max_window_layers must be an integer in [0, {layers}], got {mwl!r}")
    if problems:
        raise Qwen2ConfigError(problems)

    return Qwen2Config(
        hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv,
        intermediate_size=raw["intermediate_size"], max_position_embeddings=raw["max_position_embeddings"],
        vocab_size=vocab, rms_norm_eps=float(eps), rope_theta=float(theta), tie_word_embeddings=tie,
        use_sliding_window=use_sw, sliding_window=window if use_sw else None, max_window_layers=mwl,
    )


def expected_tensors(cfg: Qwen2Config) -> dict[str, tuple[int, ...]]:
    """logical name -> exact shape (HF orientation) for every REQUIRED tensor, QKV biases included."""
    h, i, kv = cfg.hidden_size, cfg.intermediate_size, cfg.kv_dim
    out: dict[str, tuple[int, ...]] = {"tok_embeddings.weight": (cfg.vocab_size or 0, h), "final_norm.weight": (h,)}
    if not cfg.tie_word_embeddings:
        out["output.weight"] = (cfg.vocab_size or 0, h)
    for n in range(cfg.num_hidden_layers):
        p = f"layers.{n}."
        out.update({
            p + "attn_norm.weight": (h,), p + "mlp_norm.weight": (h,),
            p + "attn.q.weight": (h, h), p + "attn.q.bias": (h,),
            p + "attn.k.weight": (kv, h), p + "attn.k.bias": (kv,),
            p + "attn.v.weight": (kv, h), p + "attn.v.bias": (kv,),
            p + "attn.o.weight": (h, h),
            p + "mlp.gate.weight": (i, h), p + "mlp.up.weight": (i, h), p + "mlp.down.weight": (h, i),
        })
    return out


def _config_mapping(source: TensorSource, tensors: list[TensorInfo]) -> tuple[Mapping[str, Any], Optional[bool]]:
    """Raw config evidence for a source: GGUF kv metadata, or the HF config.json content."""
    meta = source.metadata()
    if "general.architecture" in meta:  # GGUF
        arch = str(meta["general.architecture"]).strip().lower()
        raw: dict[str, Any] = {"model_type": arch}
        keys = {"hidden_size": "embedding_length", "num_hidden_layers": "block_count",
                "num_attention_heads": "attention.head_count", "num_key_value_heads": "attention.head_count_kv",
                "intermediate_size": "feed_forward_length", "max_position_embeddings": "context_length",
                "rms_norm_eps": "attention.layer_norm_rms_epsilon", "rope_theta": "rope.freq_base"}
        for canon, suffix in keys.items():
            if f"{arch}.{suffix}" in meta:
                raw[canon] = meta[f"{arch}.{suffix}"]
        sw = meta.get(f"{arch}.attention.sliding_window")
        if sw is not None:
            raw.update({"use_sliding_window": True, "sliding_window": sw, "max_window_layers": 0})
        names = {to_logical(t.name, strict=False) for t in tensors}
        return raw, "output.weight" not in names  # llama.cpp convention: no output tensor => tied
    cfg = meta.get("config")
    if not isinstance(cfg, Mapping) and meta.get("config_path"):
        try:
            cfg = json.loads(Path(meta["config_path"]).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            cfg = None
    if not isinstance(cfg, Mapping):
        raise Qwen2ConfigError(["no config.json content available for this source"])
    return cfg, None


class Qwen2Architecture(ModelArchitecture):
    def arch_name(self) -> str:
        return ARCH

    def required_tensors(self, config: dict[str, Any]) -> list[str]:
        """HF-style names of every required tensor for ``config`` (raw HF or canonical keys)."""
        cfg = parse_config(config, vocab_hint=config.get("vocab_size") or 1)
        return [from_logical(name, HF) for name in expected_tensors(cfg)]

    def validate(self, source: TensorSource) -> CompatibilityReport:
        fmt = source.format_name()
        try:
            tensors = source.list_tensors()
            raw, tie_hint = _config_mapping(source, tensors)
        except Qwen2ConfigError as exc:
            return CompatibilityReport(fmt, None, CompatibilityLevel.PARSED, False, exc.problems)
        except Exception as exc:  # noqa: BLE001 - any unreadable source is a clean negative report
            return CompatibilityReport(fmt, None, CompatibilityLevel.DISCOVERED, False, [f"source unreadable: {type(exc).__name__}: {exc}"])

        ident = identify(raw)
        if ident.arch != ARCH:
            why = f"architecture is {ident.arch!r}, not {ARCH!r}" if ident.arch else f"architecture not identified: {ident.reason}"
            return CompatibilityReport(fmt, ident.arch, CompatibilityLevel.PARSED, False, [why])

        by_logical: dict[str, TensorInfo] = {}
        for t in tensors:
            by_logical.setdefault(to_logical(t.name, strict=False), t)
        embed = by_logical.get("tok_embeddings.weight")
        vocab_hint = None
        if embed is not None and len(embed.shape) == 2:
            h = raw.get("hidden_size")
            vocab_hint = next((d for d in embed.shape if d != h), embed.shape[0])
        try:
            cfg = parse_config(raw, vocab_hint=vocab_hint, tie_hint=tie_hint)
        except Qwen2ConfigError as exc:
            return CompatibilityReport(fmt, ARCH, CompatibilityLevel.ARCHITECTURE_RECOGNIZED, False, exc.problems)

        reasons: list[str] = []
        reversed_ok = fmt == "gguf"  # llama.cpp may store dims innermost-first
        for logical, shape in expected_tensors(cfg).items():
            t = by_logical.get(logical)
            hf_name = from_logical(logical, HF)
            if t is None:
                kind = "QKV bias tensor" if logical.endswith(".bias") else "tensor"
                reasons.append(f"missing required {kind} {hf_name!r}")
                continue
            got = tuple(t.shape)
            if got != shape and not (reversed_ok and got == shape[::-1]):
                reasons.append(f"tensor {t.name!r} has shape {got}, expected {shape}")
            if t.dtype not in WEIGHT_DTYPES:
                reasons.append(f"tensor {t.name!r} has unsupported dtype {t.dtype!r}")
            elif logical.endswith((".bias", "norm.weight")) and t.dtype not in FLOAT_DTYPES:
                reasons.append(f"tensor {t.name!r} must be a float dtype, got {t.dtype!r}")
        o_bias = by_logical.get("layers.0.attn.o.bias")
        if o_bias is not None and tuple(o_bias.shape) != (cfg.hidden_size,):
            reasons.append(f"optional o_proj bias {o_bias.name!r} has shape {tuple(o_bias.shape)}")

        if reasons:
            return CompatibilityReport(fmt, ARCH, CompatibilityLevel.ARCHITECTURE_RECOGNIZED, False, reasons)
        return CompatibilityReport(fmt, ARCH, CompatibilityLevel.TENSORS_SUPPORTED, True, [])


# ----------------------------------------------------------------------------- self-test


class _View(TensorSource):
    """In-memory mutation of a real source (drop/reshape tensors, override metadata). Copies no weights."""

    def __init__(self, inner: TensorSource, drop=(), reshape=None, dtype=None, meta_update=None, drop_meta=()):
        self._inner = inner
        self._drop, self._reshape, self._dtype = set(drop), dict(reshape or {}), dict(dtype or {})
        self._meta = dict(inner.metadata())
        self._meta.update(meta_update or {})
        for k in drop_meta:
            self._meta.pop(k, None)

    def format_name(self) -> str:
        return self._inner.format_name()

    def metadata(self) -> dict:
        return dict(self._meta)

    def list_tensors(self):
        out = []
        for t in self._inner.list_tensors():
            if t.name in self._drop:
                continue
            out.append(TensorInfo(t.name, self._reshape.get(t.name, t.shape), self._dtype.get(t.name, t.dtype), t.offset, t.nbytes, t.shard_path))
        return out

    def read_tensor_view(self, name: str) -> memoryview:
        return self._inner.read_tensor_view(name)

    def close(self) -> None:
        pass


def _selftest() -> int:
    from atlas.sources.factory import open_tensor_source

    failures: list[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    arch = Qwen2Architecture()
    L = CompatibilityLevel
    base = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                intermediate_size=128, max_position_embeddings=256, vocab_size=256)

    # --- config validation -----------------------------------------------------
    cfg = parse_config(base)
    check("valid config parses; head_dim=16, kv_dim=32", (cfg.head_dim, cfg.kv_dim) == (16, 32))
    bad_cases = {
        "hidden not divisible by heads": dict(base, hidden_size=65),
        "heads not multiple of kv heads": dict(base, num_key_value_heads=3),
        "kv heads exceed heads": dict(base, num_key_value_heads=8),
        "zero layers": dict(base, num_hidden_layers=0),
        "bool as int": dict(base, num_hidden_layers=True),
        "negative rope_theta": dict(base, rope_theta=-1.0),
        "rms eps out of range": dict(base, rms_norm_eps=2.0),
        "odd head_dim": dict(base, hidden_size=60, num_attention_heads=4, num_key_value_heads=2),
        "sliding on without window": dict(base, use_sliding_window=True),
        "window beyond context": dict(base, use_sliding_window=True, sliding_window=999),
        "max_window_layers > layers": dict(base, use_sliding_window=True, sliding_window=64, max_window_layers=9),
        "tie flag not bool": dict(base, tie_word_embeddings="yes"),
    }
    missing = {k for k in base if k != "vocab_size"}
    bad = []
    for label, c in bad_cases.items():
        try:
            parse_config(c)
            bad.append(label)
        except Qwen2ConfigError:
            pass
    check(f"{len(bad_cases)} invalid configs rejected", not bad)
    if bad:
        print("     accepted:", bad)
    try:
        parse_config({k: v for k, v in base.items() if k != "hidden_size"})
        check("missing key rejected", False)
    except Qwen2ConfigError as exc:
        check("missing key rejected with key name", "hidden_size" in str(exc))
    _ = missing

    sw = parse_config(dict(base, use_sliding_window=True, sliding_window=128, max_window_layers=1, num_hidden_layers=4))
    check("sliding window: layers >= max_window_layers use it", sw.sliding_window_layers() == [1, 2, 3])
    check("sliding window disabled -> no layers, window None", parse_config(dict(base, sliding_window=128)).sliding_window_layers() == [] and parse_config(dict(base, sliding_window=128)).sliding_window is None)

    # --- required tensors ---------------------------------------------------------------
    names = arch.required_tensors(dict(base))
    check("required_tensors includes q/k/v biases for every layer", all(f"model.layers.{n}.self_attn.{p}_proj.bias" in names for n in (0, 1) for p in "qkv"))
    check("o_proj bias is not required", not any("o_proj.bias" in n for n in names))
    check("untied: lm_head required; tied: not", "lm_head.weight" in names and "lm_head.weight" not in arch.required_tensors(dict(base, tie_word_embeddings=True)))
    check("required count = 2 layers x 12 + embed + norm + head = 27", len(names) == 2 * 12 + 3)

    # --- real Qwen2 fixtures -----------------------------------------------------------------
    fx = _ROOT / "fixtures"
    q_gguf, q_st = fx / "golden_qwen2_tiny" / "model_f32.gguf", fx / "golden_qwen2_tiny" / "single_safetensors"
    check("golden qwen2 fixtures present", q_gguf.is_file() and q_st.is_dir())
    for label, path in (("GGUF", q_gguf), ("Safetensors", q_st)):
        with open_tensor_source(path) as s:
            check(f"{label}: required_tensors() == the fixture's actual tensor set", set(names) == {t.name for t in s.list_tensors()})
            r = arch.validate(s)
        check(f"golden Qwen2 {label} -> TENSORS_SUPPORTED", r.supported and r.level == L.TENSORS_SUPPORTED and r.architecture == "qwen2" and r.reasons == [])

    # --- rejection: missing bias tensors ----------------------------------------------------------------
    for label, path, name_fmt in (("GGUF", q_gguf, "model.layers.{}.self_attn.{}_proj.bias"), ("Safetensors", q_st, "model.layers.{}.self_attn.{}_proj.bias")):
        with open_tensor_source(path) as s:
            for proj in "qkv":
                r = arch.validate(_View(s, drop={name_fmt.format(0, proj)}))
                ok = (not r.supported and r.level == L.ARCHITECTURE_RECOGNIZED and len(r.reasons) == 1
                      and "QKV bias" in r.reasons[0] and name_fmt.format(0, proj) in r.reasons[0])
                check(f"{label}: missing {proj}_proj.bias on layer 0 rejected, names the tensor", ok)
            r = arch.validate(_View(s, drop={name_fmt.format(1, p) for p in "qkv"}))
            check(f"{label}: all 3 biases missing on layer 1 -> 3 reasons", len(r.reasons) == 3 and not r.supported)

    # --- rejection: other defects (real source, in-memory mutation) -----------------------------------------------
    with open_tensor_source(q_st) as s:
        r = arch.validate(_View(s, reshape={"model.layers.0.self_attn.k_proj.bias": (64,)}))
        check("wrong bias shape rejected", not r.supported and "k_proj.bias" in r.reasons[0] and "expected (32,)" in r.reasons[0])
        r = arch.validate(_View(s, dtype={"model.layers.1.self_attn.v_proj.bias": "I8"}))
        check("integer-typed bias rejected", not r.supported and any("must be a float dtype" in x for x in r.reasons))
        r = arch.validate(_View(s, dtype={"model.layers.0.mlp.up_proj.weight": "IQ1_S"}))
        check("unsupported dtype rejected", not r.supported and any("unsupported dtype 'IQ1_S'" in x for x in r.reasons))
        r = arch.validate(_View(s, drop={"lm_head.weight"}))
        check("untied model without lm_head rejected", not r.supported and any("lm_head.weight" in x for x in r.reasons))
        r = arch.validate(_View(s, drop={"model.embed_tokens.weight"}))
        check("missing embedding rejected", not r.supported)
        r = arch.validate(_View(s, drop={"model.layers.1.mlp.down_proj.weight"}))
        check("missing MLP weight rejected", not r.supported and any("down_proj" in x for x in r.reasons))
    with open_tensor_source(q_gguf) as g:
        r = arch.validate(_View(g, drop={"lm_head.weight"}))
        check("GGUF without output tensor is treated as tied -> still supported", r.supported)
        r = arch.validate(_View(g, meta_update={"qwen2.attention.head_count": 5}))
        check("GGUF bad head_count -> config problem, ARCHITECTURE_RECOGNIZED", not r.supported and r.level == L.ARCHITECTURE_RECOGNIZED and any("divisible" in x or "multiple" in x for x in r.reasons))
        r = arch.validate(_View(g, meta_update={"qwen2.attention.sliding_window": 128}))
        check("GGUF sliding_window metadata accepted", r.supported)
        r = arch.validate(_View(g, meta_update={"qwen2.attention.sliding_window": 100000}))
        check("GGUF sliding_window beyond context rejected", not r.supported and any("exceeds max_position_embeddings" in x for x in r.reasons))
        r = arch.validate(_View(g, drop_meta={"qwen2.block_count"}))
        check("GGUF missing block_count rejected", not r.supported and any("num_hidden_layers" in x for x in r.reasons))

    # --- wrong / unknown architecture -----------------------------------------------------------------------------
    with open_tensor_source(fx / "golden_llama_tiny" / "model_f32.gguf") as ll:
        r = arch.validate(ll)
        check("Llama fixture is not Qwen2: PARSED, unsupported, says llama", not r.supported and r.level == L.PARSED and r.architecture == "llama" and "not 'qwen2'" in r.reasons[0])
    with open_tensor_source(q_gguf) as g:
        r = arch.validate(_View(g, meta_update={"general.architecture": "rwkv99"}))
        check("unknown architecture -> PARSED, architecture None", not r.supported and r.architecture is None and r.level == L.PARSED)

    class _Broken(TensorSource):
        def format_name(self): return "gguf"
        def metadata(self): raise OSError("disk gone")
        def list_tensors(self): return []
        def read_tensor_view(self, name): raise KeyError(name)
        def close(self): pass

    r = arch.validate(_Broken())
    check("unreadable source -> DISCOVERED with reason, no exception", not r.supported and r.level == L.DISCOVERED and "disk gone" in r.reasons[0])
    check("arch_name", arch.arch_name() == "qwen2")

    if failures:
        print(f"ATLAS-082 FAIL: {failures}")
        return 1
    print("ATLAS-082 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
