"""Bitwise operators & byte-slice literals (b"...") for Whisper (.wh) v0.2."""
from __future__ import annotations

from dataclasses import dataclass


def eval_bitwise(op: str, a: int, b: int | None = None) -> int:
    """Evaluate Whisper bitwise operators (&, |, ^, <<, >>, ~)."""
    if op == "~":
        return ~a
    if b is None:
        raise ValueError(f"Binary bitwise operator {op!r} requires two operands")
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op == "<<":
        if b < 0:
            raise ValueError("Negative shift count")
        return a << b
    if op == ">>":
        if b < 0:
            raise ValueError("Negative shift count")
        return a >> b
    raise ValueError(f"Unknown bitwise operator: {op!r}")


@dataclass(frozen=True)
class BytesSlice:
    """First-class immutable Bytes literal for binary protocols."""

    data: bytes

    @classmethod
    def from_literal(cls, raw: bytes | bytearray | str) -> BytesSlice:
        if isinstance(raw, str):
            return cls(raw.encode("latin-1"))
        return cls(bytes(raw))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key: int | slice) -> int | BytesSlice:
        if isinstance(key, slice):
            return BytesSlice(self.data[key])
        return self.data[key]

    def hex(self) -> str:
        return self.data.hex()

    def to_uint16_be(self, offset: int = 0) -> int:
        return int.from_bytes(self.data[offset : offset + 2], "big")


def main() -> int:
    assert eval_bitwise("&", 0b1100, 0b1010) == 0b1000
    assert eval_bitwise("|", 0b1100, 0b1010) == 0b1110
    assert eval_bitwise("^", 0b1100, 0b1010) == 0b0110
    assert eval_bitwise("<<", 1, 4) == 16
    assert eval_bitwise(">>", 16, 2) == 4
    assert eval_bitwise("~", 0) == -1

    pkt = BytesSlice.from_literal(b"\x00\x2aWH")
    assert len(pkt) == 4
    assert pkt.to_uint16_be(0) == 42
    assert pkt[2:4] == BytesSlice(b"WH")
    print("WHISP_230_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
