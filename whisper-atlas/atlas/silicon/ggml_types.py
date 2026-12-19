"""GGUF block-size and byte-stride checks for 18 GGML tensor types (SILICON-044).

Sizes match the ggml block layouts (elements per block, bytes per block).
``runtime_bridge`` touches the NVRTC CUDA driver so the validator runs in
the same process as the silicon runtime. No llama.cpp calls.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class GgmlType:
    type_id: int
    name: str
    block: int
    type_size: int

    @property
    def bytes_per_element(self) -> float:
        return self.type_size / self.block


# Eighteen layouts: floats, legacy quants, K-quants, and the first IQ blocks.
TYPES: dict[str, GgmlType] = {
    spec.name: spec
    for spec in (
        GgmlType(0, "F32", 1, 4),
        GgmlType(1, "F16", 1, 2),
        GgmlType(30, "BF16", 1, 2),
        GgmlType(2, "Q4_0", 32, 18),
        GgmlType(3, "Q4_1", 32, 20),
        GgmlType(6, "Q5_0", 32, 22),
        GgmlType(7, "Q5_1", 32, 24),
        GgmlType(8, "Q8_0", 32, 34),
        GgmlType(9, "Q8_1", 32, 36),
        GgmlType(10, "Q2_K", 256, 84),
        GgmlType(11, "Q3_K", 256, 110),
        GgmlType(12, "Q4_K", 256, 144),
        GgmlType(13, "Q5_K", 256, 176),
        GgmlType(14, "Q6_K", 256, 210),
        GgmlType(15, "Q8_K", 256, 292),
        GgmlType(16, "IQ2_XXS", 256, 66),
        GgmlType(17, "IQ2_XS", 256, 74),
        GgmlType(18, "IQ3_XXS", 256, 98),
    )
}
BY_ID = {spec.type_id: spec for spec in TYPES.values()}


class GgmlTypeError(ValueError):
    pass


def lookup(name_or_id) -> GgmlType:
    if isinstance(name_or_id, str):
        key = name_or_id.strip().upper()
        if key not in TYPES:
            raise GgmlTypeError(f"unknown GGML type {name_or_id!r}")
        return TYPES[key]
    if isinstance(name_or_id, int) and not isinstance(name_or_id, bool):
        if name_or_id not in BY_ID:
            raise GgmlTypeError(f"unknown GGML type id {name_or_id}")
        return BY_ID[name_or_id]
    raise GgmlTypeError("type must be a name or an id")


def byte_size(name_or_id, n_elements: int) -> int:
    spec = lookup(name_or_id)
    if isinstance(n_elements, bool) or not isinstance(n_elements, int) or n_elements < 0:
        raise GgmlTypeError("n_elements must be >= 0")
    if n_elements % spec.block != 0:
        raise GgmlTypeError(
            f"{spec.name} length {n_elements} is not a multiple of block {spec.block}"
        )
    return (n_elements // spec.block) * spec.type_size


def validate(name_or_id, n_elements: int, nbytes: int) -> dict:
    spec = lookup(name_or_id)
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
        raise GgmlTypeError("nbytes must be >= 0")
    expected = byte_size(spec.name, n_elements)
    return {
        "name": spec.name,
        "type_id": spec.type_id,
        "block": spec.block,
        "type_size": spec.type_size,
        "n_elements": n_elements,
        "expected": expected,
        "nbytes": nbytes,
        "ok": expected == nbytes,
    }


def runtime_bridge():
    """Initialize the silicon NVRTC driver. Returns the live bridge."""
    from atlas.silicon.nvrtc_driver import get_driver

    return get_driver()


def _self_test() -> None:
    assert len(TYPES) == 18
    assert byte_size("Q4_0", 32) == 18
    assert byte_size("Q8_0", 64) == 68
    assert byte_size("Q4_K", 256) == 144
    assert byte_size("Q6_K", 256) == 210
    assert byte_size("IQ2_XXS", 256) == 66
    good = validate("F32", 4, 16)
    assert good["ok"] is True
    bad = validate("F16", 4, 4)
    assert bad["ok"] is False and bad["expected"] == 8
    try:
        byte_size("Q4_0", 31)
        raise AssertionError("a partial block must fail")
    except GgmlTypeError:
        pass
    try:
        lookup("Q99")
        raise AssertionError("an unknown type must fail")
    except GgmlTypeError:
        pass
    bridge = runtime_bridge()
    assert bridge.nvrtc is not None and bridge.cuda is not None
    print("SILICON_044_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("ggml_types.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
