"""SILICON-044: GGML block sizes and byte strides for 18 tensor types."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.ggml_types import GgmlTypeError, TYPES, byte_size, lookup, runtime_bridge, validate


def test_eighteen_types_have_unique_ids_and_known_strides():
    assert len(TYPES) == 18
    assert len({spec.type_id for spec in TYPES.values()}) == 18
    assert byte_size("Q4_0", 32) == 18
    assert byte_size("Q4_1", 32) == 20
    assert byte_size("Q5_0", 32) == 22
    assert byte_size("Q5_1", 32) == 24
    assert byte_size("Q8_0", 32) == 34
    assert byte_size("Q8_1", 32) == 36
    assert byte_size("Q2_K", 256) == 84
    assert byte_size("Q3_K", 256) == 110
    assert byte_size("Q4_K", 256) == 144
    assert byte_size("Q5_K", 256) == 176
    assert byte_size("Q6_K", 512) == 420
    assert byte_size("Q8_K", 256) == 292
    assert byte_size("IQ2_XXS", 256) == 66
    assert byte_size("IQ2_XS", 256) == 74
    assert byte_size("IQ3_XXS", 256) == 98
    assert byte_size(0, 2) == 8
    assert lookup("bf16").name == "BF16"


def test_validate_accepts_exact_bytes_and_rejects_partial_blocks():
    report = validate("F32", 8, 32)
    assert report["ok"] is True
    assert report["expected"] == 32
    mismatch = validate("F16", 8, 8)
    assert mismatch["ok"] is False
    assert mismatch["expected"] == 16
    try:
        byte_size("Q8_0", 16)
        raise AssertionError("a partial Q8_0 block must fail")
    except GgmlTypeError as exc:
        assert "multiple" in str(exc)
    try:
        lookup(99)
        raise AssertionError("an unknown type id must fail")
    except GgmlTypeError as exc:
        assert "99" in str(exc)


def test_runtime_bridge_initializes():
    bridge = runtime_bridge()
    assert bridge.cuda is not None
    assert bridge.nvrtc is not None
