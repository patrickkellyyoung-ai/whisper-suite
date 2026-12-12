"""Declarative logical tensor-name mapper (ATLAS-068).

Maps Hugging Face llama-style names (``model.layers.0.self_attn.q_proj.weight``)
and llama.cpp GGUF names (``blk.0.attn_q.weight``) onto one canonical logical
namespace (``layers.0.attn.q.weight``) so every TensorSource can be addressed
identically regardless of container format.

The mapping is a declarative table of (logical template, HF template, GGUF
template). Templates use ``{i}`` for the layer index; the same table drives
HF->logical, GGUF->logical, and the reverse directions.

Pass token on self-test: ATLAS-068 PASS
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys
from typing import Dict, Iterable, List, Optional, Tuple

HF = "hf"
GGUF = "gguf"
LOGICAL = "logical"

# (logical, hf, gguf)  -- "{i}" is the layer index placeholder.
_TABLE: List[Tuple[str, str, str]] = [
    ("tok_embeddings.weight", "model.embed_tokens.weight", "token_embd.weight"),
    ("final_norm.weight", "model.norm.weight", "output_norm.weight"),
    ("final_norm.bias", "model.norm.bias", "output_norm.bias"),
    ("output.weight", "lm_head.weight", "output.weight"),
    ("rope_freqs", "model.rotary_emb.inv_freq", "rope_freqs.weight"),
    ("layers.{i}.attn_norm.weight", "model.layers.{i}.input_layernorm.weight", "blk.{i}.attn_norm.weight"),
    ("layers.{i}.attn_norm.bias", "model.layers.{i}.input_layernorm.bias", "blk.{i}.attn_norm.bias"),
    ("layers.{i}.mlp_norm.weight", "model.layers.{i}.post_attention_layernorm.weight", "blk.{i}.ffn_norm.weight"),
    ("layers.{i}.mlp_norm.bias", "model.layers.{i}.post_attention_layernorm.bias", "blk.{i}.ffn_norm.bias"),
    ("layers.{i}.attn.q.weight", "model.layers.{i}.self_attn.q_proj.weight", "blk.{i}.attn_q.weight"),
    ("layers.{i}.attn.q.bias", "model.layers.{i}.self_attn.q_proj.bias", "blk.{i}.attn_q.bias"),
    ("layers.{i}.attn.k.weight", "model.layers.{i}.self_attn.k_proj.weight", "blk.{i}.attn_k.weight"),
    ("layers.{i}.attn.k.bias", "model.layers.{i}.self_attn.k_proj.bias", "blk.{i}.attn_k.bias"),
    ("layers.{i}.attn.v.weight", "model.layers.{i}.self_attn.v_proj.weight", "blk.{i}.attn_v.weight"),
    ("layers.{i}.attn.v.bias", "model.layers.{i}.self_attn.v_proj.bias", "blk.{i}.attn_v.bias"),
    ("layers.{i}.attn.o.weight", "model.layers.{i}.self_attn.o_proj.weight", "blk.{i}.attn_output.weight"),
    ("layers.{i}.attn.o.bias", "model.layers.{i}.self_attn.o_proj.bias", "blk.{i}.attn_output.bias"),
    ("layers.{i}.mlp.gate.weight", "model.layers.{i}.mlp.gate_proj.weight", "blk.{i}.ffn_gate.weight"),
    ("layers.{i}.mlp.up.weight", "model.layers.{i}.mlp.up_proj.weight", "blk.{i}.ffn_up.weight"),
    ("layers.{i}.mlp.down.weight", "model.layers.{i}.mlp.down_proj.weight", "blk.{i}.ffn_down.weight"),
]


class UnknownTensorName(KeyError):
    """Raised when a name matches no mapping rule (strict mode)."""


class NameCollision(ValueError):
    """Raised when two source names resolve to the same logical key."""


def _compile(template: str) -> "re.Pattern[str]":
    pat = re.escape(template).replace(re.escape("{i}"), r"(?P<i>\d+)")
    return re.compile("^" + pat + "$")


_COLUMN = {LOGICAL: 0, HF: 1, GGUF: 2}
_REGEX: Dict[str, List[Tuple["re.Pattern[str]", Tuple[str, str, str]]]] = {
    conv: [(_compile(row[col]), row) for row in _TABLE] for conv, col in _COLUMN.items()
}


def _match(name: str, convention: str) -> Optional[Tuple[Tuple[str, str, str], Optional[str]]]:
    for rx, row in _REGEX[convention]:
        m = rx.match(name)
        if m:
            return row, m.groupdict().get("i")
    return None


def _render(row: Tuple[str, str, str], convention: str, idx: Optional[str]) -> str:
    t = row[_COLUMN[convention]]
    return t.replace("{i}", idx) if idx is not None else t


def detect_convention(name: str) -> Optional[str]:
    """Return 'logical', 'hf', 'gguf' or None for a tensor name."""
    for conv in (LOGICAL, HF, GGUF):
        if _match(name, conv):
            return conv
    return None


def to_logical(name: str, strict: bool = True) -> str:
    """Resolve an HF, GGUF, or already-logical name to its logical key."""
    if not isinstance(name, str) or not name:
        raise ValueError("tensor name must be a non-empty string")
    for conv in (HF, GGUF, LOGICAL):
        hit = _match(name, conv)
        if hit:
            return _render(hit[0], LOGICAL, hit[1])
    if strict:
        raise UnknownTensorName(name)
    return name


def from_logical(logical: str, convention: str) -> str:
    """Render a logical key in the 'hf' or 'gguf' convention."""
    if convention not in (HF, GGUF):
        raise ValueError("convention must be 'hf' or 'gguf'")
    hit = _match(logical, LOGICAL)
    if not hit:
        raise UnknownTensorName(logical)
    return _render(hit[0], convention, hit[1])


def map_names(names: Iterable[str], strict: bool = True) -> Dict[str, str]:
    """Return {logical_key: source_name}; raises NameCollision on duplicates."""
    out: Dict[str, str] = {}
    for n in names:
        key = to_logical(n, strict=strict)
        if key in out and out[key] != n:
            raise NameCollision(f"{out[key]!r} and {n!r} both map to {key!r}")
        out[key] = n
    return out


def layer_index(logical: str) -> Optional[int]:
    m = re.match(r"^layers\.(\d+)\.", logical)
    return int(m.group(1)) if m else None


# ----------------------------------------------------------------------------- self-test


def _read_safetensors_names(path: str) -> List[str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return [k for k in hdr if k != "__metadata__"]


_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_gguf_names(path: str) -> List[str]:
    def rd(f, fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def rstr(f):
        return f.read(rd(f, "<Q")).decode("utf-8")

    def skip(f, t):
        if t == 8:
            rstr(f)
        elif t == 9:
            et, c = rd(f, "<I"), rd(f, "<Q")
            for _ in range(c):
                skip(f, et)
        else:
            f.read(_SCALAR[t])

    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("bad gguf magic")
        rd(f, "<I")
        tc, kc = rd(f, "<Q"), rd(f, "<Q")
        for _ in range(kc):
            rstr(f)
            skip(f, rd(f, "<I"))
        names = []
        for _ in range(tc):
            names.append(rstr(f))
            for _ in range(rd(f, "<I")):
                rd(f, "<Q")
            rd(f, "<I")
            rd(f, "<Q")
    return names


def _selftest() -> int:
    failures: List[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    hf = "model.layers.0.self_attn.q_proj.weight"
    gg = "blk.0.attn_q.weight"
    check("HF and GGUF q_proj resolve to identical logical key", to_logical(hf) == to_logical(gg) == "layers.0.attn.q.weight")
    check("multi-digit layer index (31)", to_logical("model.layers.31.mlp.down_proj.weight") == to_logical("blk.31.ffn_down.weight") == "layers.31.mlp.down.weight")
    check("logical keys are idempotent", to_logical("layers.7.attn.k.weight") == "layers.7.attn.k.weight")

    # Every table row: HF == GGUF == logical, and both directions round-trip.
    ok_rows = True
    for logical_t, hf_t, gg_t in _TABLE:
        for i in ("0", "5", "127"):
            L, H, G = (t.replace("{i}", i) for t in (logical_t, hf_t, gg_t))
            if not (to_logical(H) == to_logical(G) == L and from_logical(L, HF) == H and from_logical(L, GGUF) == G):
                ok_rows = False
    check(f"all {len(_TABLE)} table rows resolve identically and round-trip", ok_rows)

    check("embedding/head/norm top-level names",
          to_logical("model.embed_tokens.weight") == to_logical("token_embd.weight") == "tok_embeddings.weight"
          and to_logical("lm_head.weight") == to_logical("output.weight") == "output.weight"
          and to_logical("model.norm.weight") == to_logical("output_norm.weight") == "final_norm.weight")
    check("detect_convention", detect_convention(hf) == HF and detect_convention(gg) == GGUF and detect_convention("layers.1.attn.v.weight") == LOGICAL and detect_convention("junk") is None)
    check("layer_index", layer_index("layers.12.attn.q.weight") == 12 and layer_index("output.weight") is None)

    for bad in ("model.layers.x.self_attn.q_proj.weight", "blk..attn_q.weight", "model.layers.0.self_attn.q_proj.weight.extra", "prefix.blk.0.attn_q.weight", ""):
        try:
            to_logical(bad)
            check(f"rejects {bad!r}", False)
        except (UnknownTensorName, ValueError):
            check(f"rejects {bad!r}", True)
    check("non-strict passes unknown through", to_logical("custom.thing", strict=False) == "custom.thing")
    try:
        from_logical("layers.0.attn.q.weight", "onnx")
        check("from_logical rejects bad convention", False)
    except ValueError:
        check("from_logical rejects bad convention", True)

    try:
        map_names([hf, "layers.0.attn.q.weight"])
        check("collision detected", False)
    except NameCollision:
        check("collision detected", True)
    check("same name twice is not a collision", map_names([hf, hf]) == {"layers.0.attn.q.weight": hf})

    # Real golden fixtures: container-independent identical logical key sets.
    fx = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fixtures", "golden_llama_tiny"))
    st_path = os.path.join(fx, "single_safetensors", "model.safetensors")
    gg_path = os.path.join(fx, "model_f32.gguf")
    if os.path.isfile(st_path) and os.path.isfile(gg_path):
        st_names, gg_names = _read_safetensors_names(st_path), _read_gguf_names(gg_path)
        st_map, gg_map = map_names(st_names), map_names(gg_names)
        check(f"golden fixtures: {len(st_map)} Safetensors == {len(gg_map)} GGUF logical keys", len(st_map) > 0 and set(st_map) == set(gg_map))
    else:
        check("golden fixtures present", False)

    if failures:
        print(f"ATLAS-068 FAIL: {failures}")
        return 1
    print("ATLAS-068 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
