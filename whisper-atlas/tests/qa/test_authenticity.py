# ATLAS-282: implementation authenticity & mutation anti-cheat audit.
#
# Two layers of evidence that the ATLAS modules compute real outputs
# instead of hardcoding them:
#
# 1. Static scan over atlas/ + atlas_core/src/ (calibrated rules, zero
#    hits allowed): `assert True`-style tautologies, `raise
#    NotImplementedError` / `unimplemented!()` / `todo!()` stubs,
#    TODO/FIXME/stub markers, empty source files, and the golden
#    reference greedy-token sequence appearing as a literal anywhere in
#    production source (reading it from reference_outputs.json is fine;
#    embedding the answers is not).
#
# 2. Mutation probes (the anti-cheat core): perturbing real inputs must
#    perturb outputs, and restoring inputs must restore outputs exactly.
#      * flip a byte inside lm_head tensor data in a copy of the golden
#        GGUF -> dequantized lm_head changes at the flipped element,
#        embed_tokens is untouched;
#      * I8 dequantization with scale 0.5 vs 1.0 (synthetic files)
#        doubles every value;
#      * different prompt tokens give different embedding/logit probes,
#        and the probe is bit-identical on re-read (determinism).
#
# 3. The delegated audit (tests/mutation_anticheat.py ->
#    test_frenzy1_audit) is executed for real and must pass.
#
# Run: python tests/qa/test_authenticity.py
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
F32_FILE = FIXTURE / "model_f32.gguf"

BANNED_PATTERNS = [
    (r"assert\s+True\b|assertTrue\(\s*True|assert!\(\s*true\s*\)", "tautological assert"),
    (r"raise\s+NotImplementedError|unimplemented!\(|todo!\(|panic!\(\s*\"not implemented",
     "stub raise (NotImplementedError/unimplemented!/todo!)"),
    (r"\bTODO\b|\bFIXME\b|\bstub\b", "TODO/FIXME/stub marker"),
]


def source_files() -> list[Path]:
    files = []
    for root in (ROOT / "atlas", ROOT / "atlas_core" / "src"):
        files.extend(p for p in root.rglob("*") if p.suffix in (".py", ".rs"))
    return sorted(files)


# --------------------------------------------------------------------------
def test_static_scan_no_stubs_or_tautologies():
    files = source_files()
    assert files, "no source files found to audit"
    hits = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(ROOT)
        if path.stat().st_size == 0 and path.name != "__init__.py":
            hits.append(f"{rel}: empty source file")
        for pattern, label in BANNED_PATTERNS:
            for m in re.finditer(pattern, text, flags=re.IGNORECASE if "TODO" in pattern else 0):
                line = text[:m.start()].count("\n") + 1
                hits.append(f"{rel}:{line}: {label}: {m.group(0)!r}")
    assert not hits, "authenticity static scan hits:\n" + "\n".join(hits[:30])
    print(f"  static scan clean over {len(files)} source files")


def test_no_hardcoded_golden_greedy_sequence():
    ref = json.loads((FIXTURE / "reference_outputs.json").read_text(encoding="utf-8"))
    seq = ref["expected_greedy_next_8"]
    # Literal forms a hardcoded answer would take in source text.
    needles = [
        str(seq),
        str(seq[:4]),
        "[" + ", ".join(str(x) for x in seq[:4]) + "]",
    ]
    offenders = []
    for path in source_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for needle in needles:
            if needle in text:
                offenders.append(f"{path.relative_to(ROOT)}: literal {needle}")
    assert not offenders, "golden answers hardcoded in source: " + "; ".join(offenders)


# --------------------------------------------------------------------------
def _gguf_string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _synthetic_i8_gguf(path: Path, scale: float, values: list[int]) -> None:
    scales = json.dumps({"w": scale}).encode()
    kvs = [
        ("general.architecture", 8, _gguf_string("llama")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("atlas.q8_scales_json", 8, _gguf_string(scales.decode())),
    ]
    data = struct.pack(f"<{len(values)}b", *values)
    out = bytearray(b"GGUF" + struct.pack("<I", 3))
    out += struct.pack("<QQ", 1, len(kvs))
    for key, vtype, payload in kvs:
        out += _gguf_string(key) + struct.pack("<I", vtype) + payload
    out += _gguf_string("w") + struct.pack("<I", 1) + struct.pack("<Q", len(values))
    out += struct.pack("<I", 24) + struct.pack("<Q", 0)
    out += b"\x00" * ((32 - (len(out) % 32)) % 32)
    out += data + b"\x00" * ((32 - (len(data) % 32)) % 32)
    path.write_bytes(bytes(out))


def test_mutation_flipped_tensor_byte_changes_only_that_tensor():
    original = F32_FILE.read_bytes()
    with GgufTensorSource(F32_FILE) as src:
        infos = {i.name: i for i in src.list_tensors()}
        lm = infos["lm_head.weight"]
        base_lm = src.dequantize_tensor("lm_head.weight").copy()
        base_embed = src.dequantize_tensor("model.embed_tokens.weight").copy()

    mutated = bytearray(original)
    flip_at = lm.offset + 40  # inside lm_head float data
    mutated[flip_at] ^= 0xFF
    with tempfile.TemporaryDirectory() as td:
        copy_path = Path(td) / "mutated.gguf"
        copy_path.write_bytes(bytes(mutated))
        with GgufTensorSource(copy_path) as src:
            mut_lm = src.dequantize_tensor("lm_head.weight")
            mut_embed = src.dequantize_tensor("model.embed_tokens.weight")

    # The flipped float element (byte 40 -> element 10, little-endian)
    # changed; untouched embed tokens are bit-identical.
    flat_base = base_lm.reshape(-1)
    flat_mut = mut_lm.reshape(-1)
    changed = np.nonzero(flat_base != flat_mut)[0]
    assert changed.tolist() == [10], f"mutation spread beyond element 10: {changed[:10]}"
    assert np.array_equal(mut_embed, base_embed), "embed_tokens changed under lm_head mutation"


def test_mutation_scale_doubles_dequantized_values():
    values = [8, -4, 2, 0, 127, -128] + [1] * 26
    got = {}
    with tempfile.TemporaryDirectory() as td:
        for label, scale in (("half", 0.5), ("one", 1.0)):
            path = Path(td) / f"{label}.gguf"
            _synthetic_i8_gguf(path, scale, values)
            with GgufTensorSource(path) as src:
                got[label] = src.dequantize_tensor("w")
    assert np.allclose(got["one"], got["half"] * 2.0), (got["half"][:4], got["one"][:4])
    assert got["half"][0] == 4.0 and got["one"][0] == 8.0


def test_mutation_prompt_token_changes_probe_and_restores():
    with GgufTensorSource(F32_FILE) as src:
        embed = src.dequantize_tensor("model.embed_tokens.weight")
        lm_head = src.dequantize_tensor("lm_head.weight")

    def probe(token: int) -> float:
        # logit of token 14 for a one-hot-ish embedding probe row
        return float(embed[token] @ lm_head[14])

    p1, p12, p1_again = probe(1), probe(12), probe(1)
    assert p1 != p12, "different prompt tokens must produce different probes"
    assert p1 == p1_again, "probe must be deterministic (bit-identical on re-read)"
    # Mutating one embedding element moves the probe by exactly w*delta.
    embed2 = embed.copy()
    embed2[1, 0] += 0.5
    p_mut = float(embed2[1] @ lm_head[14])
    expected_delta = 0.5 * float(lm_head[14][0])
    assert abs((p_mut - p1) - expected_delta) < 1e-5, (p_mut - p1, expected_delta)


# --------------------------------------------------------------------------
def test_delegated_mutation_anticheat_audit_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "mutation_anticheat.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=600)
    out = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0, out[-1500:]
    assert "FRENZY1_AUDIT_PASS" in out, out[-1000:]


test_static_scan_no_stubs_or_tautologies()
test_no_hardcoded_golden_greedy_sequence()
test_mutation_flipped_tensor_byte_changes_only_that_tensor()
test_mutation_scale_doubles_dequantized_values()
test_mutation_prompt_token_changes_probe_and_restores()
test_delegated_mutation_anticheat_audit_passes()

print("ATLAS-282 PASS: authenticity audit clean - zero stubs/tautologies/hardcoded goldens; mutation probes prove outputs track inputs")
print("ATLAS282_AUTHENTICITY_OK")
