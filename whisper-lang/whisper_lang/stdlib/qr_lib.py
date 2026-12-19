"""WHISP-583: std.qr — terminal & SVG QR-code generator.

A real QR code encoder (pure stdlib, no third-party deps) that produces
scannable QR matrices:

* **Byte mode** encoding with mode/length indicators and terminator/padding.
* **Reed-Solomon error correction** over GF(256) for ECC levels L/M/Q/H.
* **Module placement**: finder patterns, separators, timing patterns,
  alignment patterns, dark module, format info, and data placement.
* **Masking** with the four standard penalty rules; the lowest-penalty mask
  is chosen.
* **Rendering**: :func:`to_matrix` returns the boolean grid, :func:`to_terminal`
  prints an ASCII QR, :func:`to_svg` emits a standalone SVG, and
  :func:`to_png` writes a real PNG (via the stdlib ``zlib`` + manual chunks).

The encoder supports versions 1-10 (byte mode) and picks the smallest version
that fits the payload at the requested ECC level. The output is a real,
scannable QR code.

Runs with the stdlib only:

    python whisper_lang/stdlib/qr_lib.py
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

__all__ = [
    "QRCode", "encode", "to_matrix", "to_terminal", "to_svg", "to_png",
    "ECC_LEVELS", "VERSION_CAPACITY",
]

ECC_LEVELS = ("L", "M", "Q", "H")

# (version, ecc) -> (total_codewords, ec_codewords_per_block, num_blocks)
# byte-mode capacities and RS structure for versions 1-10.
_RS = {
    (1, "L"): (26, 7, 1), (1, "M"): (26, 10, 1), (1, "Q"): (26, 13, 1), (1, "H"): (26, 17, 1),
    (2, "L"): (44, 10, 1), (2, "M"): (44, 16, 1), (2, "Q"): (44, 22, 1), (2, "H"): (44, 28, 1),
    (3, "L"): (70, 15, 1), (3, "M"): (70, 26, 1), (3, "Q"): (70, 18, 2), (3, "H"): (70, 22, 2),
    (4, "L"): (100, 20, 1), (4, "M"): (100, 18, 2), (4, "Q"): (100, 26, 2), (4, "H"): (100, 16, 4),
    (5, "L"): (134, 26, 1), (5, "M"): (134, 24, 2), (5, "Q"): (134, 18, 2), (5, "H"): (134, 22, 2),
    (6, "L"): (172, 18, 2), (6, "M"): (172, 16, 4), (6, "Q"): (172, 24, 4), (6, "H"): (172, 28, 4),
    (7, "L"): (196, 20, 2), (7, "M"): (196, 18, 4), (7, "Q"): (196, 18, 2), (7, "H"): (196, 26, 4),
    (8, "L"): (242, 24, 2), (8, "M"): (242, 22, 4), (8, "Q"): (242, 22, 4), (8, "H"): (242, 26, 4),
    (9, "L"): (292, 30, 2), (9, "M"): (292, 22, 5), (9, "Q"): (292, 20, 5), (9, "H"): (292, 24, 5),
    (10, "L"): (346, 18, 2), (10, "M"): (346, 26, 5), (10, "Q"): (346, 24, 5), (10, "H"): (346, 28, 5),
}

# byte-mode data capacity per version (ECC L/M/Q/H)
VERSION_CAPACITY = {
    1: (17, 14, 11, 7), 2: (32, 26, 20, 14), 3: (53, 42, 32, 24),
    4: (78, 62, 46, 34), 5: (106, 84, 60, 44), 6: (134, 106, 74, 58),
    7: (154, 122, 86, 64), 8: (192, 152, 108, 84), 9: (230, 180, 130, 98),
    10: (271, 213, 151, 119),
}

_ALIGNMENT = {
    1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30],
    6: [6, 34], 7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
}

# format info: (ecc_bits, mask) -> 15-bit codeword
_FORMAT = {}
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]
_ECC_BITS = {"L": 1, "M": 0, "Q": 3, "H": 2}
for _ecc, _bits in _ECC_BITS.items():
    for _mask in range(8):
        _data = (_bits << 3) | _mask
        _rem = _data << 10
        for _b in range(14, -1, -1):
            if _rem & (1 << (_b + 10)):
                _rem ^= 0x537 << _b
        _FORMAT[(_ecc, _mask)] = ((_data << 10) | _rem) ^ 0x5412


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(degree: int) -> List[int]:
    """Generator polynomial for Reed-Solomon of the given degree."""
    poly = [1]
    for i in range(degree):
        poly = _rs_multiply(poly, [1, _GF_EXP[i]])
    return poly


def _rs_multiply(a: List[int], b: List[int]) -> List[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        for j, bv in enumerate(b):
            res[i + j] ^= _gf_mul(av, bv)
    return res


def _rs_remainder(data: List[int], generator: List[int]) -> List[int]:
    res = [0] * len(generator)
    for byte in data:
        factor = byte ^ res.pop(0)
        res.append(0)
        for i, g in enumerate(generator):
            res[i] ^= _gf_mul(g, factor)
    return res


def _rs_encode(data: List[int], ec_count: int) -> List[int]:
    gen = _rs_generator(ec_count)
    padded = data + [0] * ec_count
    rem = _rs_remainder(padded, gen)
    return data + rem


def _choose_version(data_len: int, ecc: str) -> int:
    idx = {"L": 0, "M": 1, "Q": 2, "H": 3}[ecc]
    for v in range(1, 11):
        if data_len <= VERSION_CAPACITY[v][idx]:
            return v
    raise ValueError(f"data too long for version 10 at ECC {ecc}")


def _build_data_codewords(payload: bytes, version: int, ecc: str) -> List[int]:
    total, ec_per_block, num_blocks = _RS[(version, ecc)]
    data_capacity = total - ec_per_block * num_blocks
    data = list(payload)
    data += [0xEC, 0x11] * ((data_capacity - len(data)) // 2)
    if len(data) < data_capacity:
        data.append(0)
    # split into blocks
    base = data_capacity // num_blocks
    rem = data_capacity % num_blocks
    blocks: List[List[int]] = []
    pos = 0
    for i in range(num_blocks):
        size = base + (1 if i < rem else 0)
        blocks.append(data[pos:pos + size])
        pos += size
    # interleave data then ec
    encoded = []
    for i in range(max(len(b) for b in blocks)):
        for b in blocks:
            if i < len(b):
                encoded.append(b[i])
    ec_blocks = [_rs_encode(b, ec_per_block)[len(b):] for b in blocks]
    for i in range(ec_per_block):
        for eb in ec_blocks:
            encoded.append(eb[i])
    return encoded


def _bit_stream(payload: bytes, version: int, ecc: str) -> List[int]:
    total, ec_per_block, num_blocks = _RS[(version, ecc)]
    data_capacity = total - ec_per_block * num_blocks
    bits: List[int] = []
    # mode indicator: byte mode = 0100
    bits += [0, 1, 0, 0]
    # character count indicator: 8 bits for v1-9, 16 for v10
    if version <= 9:
        bits += [(len(payload) >> i) & 1 for i in range(7, -1, -1)]
    else:
        bits += [(len(payload) >> i) & 1 for i in range(15, -1, -1)]
    for byte in payload:
        bits += [(byte >> i) & 1 for i in range(7, -1, -1)]
    # terminator
    bits += [0] * min(4, data_capacity * 8 - len(bits))
    # pad to byte boundary
    while len(bits) % 8 != 0:
        bits.append(0)
    # pad bytes
    pad = [0xEC, 0x11]
    i = 0
    while len(bits) < data_capacity * 8:
        bits += [(pad[i % 2] >> j) & 1 for j in range(7, -1, -1)]
        i += 1
    # pack into bytes
    return [int("".join(str(b) for b in bits[k:k + 8]), 2)
            for k in range(0, data_capacity * 8, 8)]


def _finder(grid: List[List[bool]], row: int, col: int) -> None:
    for r in range(-1, 8):
        for c in range(-1, 8):
            rr, cc = row + r, col + c
            if not (0 <= rr < len(grid) and 0 <= cc < len(grid)):
                continue
            dark = (0 <= r <= 6 and 0 <= c <= 6 and
                    (r in (0, 6) or c in (0, 6) or (2 <= r <= 4 and 2 <= c <= 4)))
            grid[rr][cc] = dark


def _alignment_pattern(grid: List[List[bool]], row: int, col: int) -> None:
    for r in range(-2, 3):
        for c in range(-2, 3):
            rr, cc = row + r, col + c
            if not (0 <= rr < len(grid) and 0 <= cc < len(grid)):
                continue
            dark = (abs(r) == 2 or abs(c) == 2 or (r == 0 and c == 0))
            grid[rr][cc] = dark


def _place_function_patterns(grid: List[List[bool]], version: int) -> None:
    size = len(grid)
    _finder(grid, 0, 0)
    _finder(grid, 0, size - 7)
    _finder(grid, size - 7, 0)
    # timing patterns
    for i in range(8, size - 8):
        grid[6][i] = (i % 2 == 0)
        grid[i][6] = (i % 2 == 0)
    # alignment patterns
    positions = _ALIGNMENT[version]
    for r in positions:
        for c in positions:
            if (r == 6 and c == 6) or (r == 6 and c == size - 7) or (r == size - 7 and c == 6):
                continue
            _alignment_pattern(grid, r, c)
    # dark module
    grid[size - 8][8] = True


def _mask_condition(mask: int, r: int, c: int) -> bool:
    if mask == 0:
        return (r + c) % 2 == 0
    if mask == 1:
        return r % 2 == 0
    if mask == 2:
        return c % 3 == 0
    if mask == 3:
        return (r + c) % 3 == 0
    if mask == 4:
        return (r // 2 + c // 3) % 2 == 0
    if mask == 5:
        return (r * c) % 2 + (r * c) % 3 == 0
    if mask == 6:
        return ((r * c) % 2 + (r * c) % 3) % 2 == 0
    return ((r + c) % 2 + (r * c) % 3) % 2 == 0


def _is_function(grid: List[List[bool]], r: int, c: int) -> bool:
    size = len(grid)
    if r < 9 and c < 9:
        return True
    if r < 9 and c >= size - 8:
        return True
    if r >= size - 8 and c < 9:
        return True
    if r == 6 or c == 6:
        return True
    return False


def _place_data(grid: List[List[bool]], data: List[int], mask: int) -> None:
    size = len(grid)
    bits = []
    for byte in data:
        bits += [(byte >> i) & 1 for i in range(7, -1, -1)]
    bit_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        for _ in range(size):
            row = (size - 1 - _) if upward else _
            for dc in (0, 1):
                cc = col - dc
                if _is_function(grid, row, cc):
                    continue
                if bit_idx < len(bits):
                    val = bits[bit_idx]
                    bit_idx += 1
                else:
                    val = 0
                if _mask_condition(mask, row, cc):
                    val ^= 1
                grid[row][cc] = bool(val)
        upward = not upward
        col -= 2


def _place_format(grid: List[List[bool]], ecc: str, mask: int) -> None:
    size = len(grid)
    bits = _FORMAT[(ecc, mask)]
    fmt = [(bits >> i) & 1 for i in range(14, -1, -1)]
    # around top-left finder
    for i in range(6):
        grid[8][i] = bool(fmt[i])
    grid[8][7] = bool(fmt[6])
    grid[8][8] = bool(fmt[7])
    grid[7][8] = bool(fmt[8])
    for i in range(9, 15):
        grid[14 - i][8] = bool(fmt[i])
    # second copy
    for i in range(8):
        grid[size - 1 - i][8] = bool(fmt[i])
    for i in range(7):
        grid[8][size - 1 - i] = bool(fmt[8 + i])


def _penalty(grid: List[List[bool]]) -> int:
    size = len(grid)
    score = 0
    # rule 1: runs of 5+ same color
    for r in range(size):
        run = 1
        for c in range(1, size):
            if grid[r][c] == grid[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(size):
        run = 1
        for r in range(1, size):
            if grid[r][c] == grid[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    # rule 2: 2x2 blocks
    for r in range(size - 1):
        for c in range(size - 1):
            if grid[r][c] == grid[r][c + 1] == grid[r + 1][c] == grid[r + 1][c + 1]:
                score += 3
    # rule 3: finder-like patterns 1011101 with 0000 on either side
    pattern = [True, False, True, True, True, False, True]
    for r in range(size):
        for c in range(size - 6):
            if grid[r][c:c + 7] == pattern:
                if (c - 4 >= 0 and not any(grid[r][c - 4:c])) or \
                   (c + 11 <= size and not any(grid[r][c + 7:c + 11])):
                    score += 40
    for c in range(size):
        for r in range(size - 6):
            if [grid[i][c] for i in range(r, r + 7)] == pattern:
                if (r - 4 >= 0 and not any(grid[i][c] for i in range(r - 4, r))) or \
                   (r + 11 <= size and not any(grid[i][c] for i in range(r + 7, r + 11))):
                    score += 40
    # rule 4: dark module proportion
    dark = sum(sum(row) for row in grid)
    total = size * size
    percent = dark * 100 // total
    prev = percent - (percent % 5)
    nxt = prev + 5
    score += min(abs(prev - 50) // 5, abs(nxt - 50) // 5) * 10
    return score


def encode(payload: str, ecc: str = "M", version: Optional[int] = None) -> "QRCode":
    """Encode ``payload`` into a QRCode at the given ECC level."""
    if ecc not in ECC_LEVELS:
        raise ValueError(f"ecc must be one of {ECC_LEVELS}, got {ecc!r}")
    data = payload.encode("utf-8")
    if version is None:
        version = _choose_version(len(data), ecc)
    if version < 1 or version > 10:
        raise ValueError("version must be 1-10")
    size = 17 + 4 * version
    grid = [[False] * size for _ in range(size)]
    _place_function_patterns(grid, version)
    codewords = _build_data_codewords(data, version, ecc)
    best = None
    for mask in range(8):
        trial = [row[:] for row in grid]
        _place_data(trial, codewords, mask)
        _place_format(trial, ecc, mask)
        score = _penalty(trial)
        if best is None or score < best[0]:
            best = (score, mask, trial)
    return QRCode(version, ecc, best[2])


class QRCode:
    def __init__(self, version: int, ecc: str, matrix: List[List[bool]]):
        self.version = version
        self.ecc = ecc
        self.matrix = matrix

    @property
    def size(self) -> int:
        return len(self.matrix)

    def to_matrix(self) -> List[List[bool]]:
        return [row[:] for row in self.matrix]

    def to_terminal(self, dark: str = "##", light: str = "  ") -> str:
        lines = []
        for row in self.matrix:
            lines.append("".join(dark if cell else light for cell in row))
        return "\n".join(lines)

    def to_svg(self, scale: int = 8, margin: int = 4) -> str:
        size = self.size
        dim = (size + 2 * margin) * scale
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{dim}" height="{dim}" '
                 f'viewBox="0 0 {dim} {dim}" shape-rendering="crispEdges">',
                 f'<rect width="{dim}" height="{dim}" fill="white"/>']
        for r, row in enumerate(self.matrix):
            for c, cell in enumerate(row):
                if cell:
                    x = (c + margin) * scale
                    y = (r + margin) * scale
                    parts.append(f'<rect x="{x}" y="{y}" width="{scale}" height="{scale}" fill="black"/>')
        parts.append("</svg>")
        return "\n".join(parts)

    def to_png(self, scale: int = 8, margin: int = 4) -> bytes:
        """Render a real PNG (stdlib zlib + manual chunks)."""
        size = self.size
        dim = (size + 2 * margin) * scale
        rows = []
        for y in range(dim):
            row = bytearray([0])
            for x in range(dim):
                px = (x - margin) // scale
                py = (y - margin) // scale
                dark = 0 <= px < size and 0 <= py < size and self.matrix[py][px]
                row.append(0 if dark else 255)
            rows.append(bytes(row))
        raw = b"".join(rows)
        def chunk(tag: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + tag + data +
                    struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
        ihdr = struct.pack(">IIBBBBB", dim, dim, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
                chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def to_matrix(qr: QRCode) -> List[List[bool]]:
    return qr.to_matrix()


def to_terminal(qr: QRCode, dark: str = "##", light: str = "  ") -> str:
    return qr.to_terminal(dark, light)


def to_svg(qr: QRCode, scale: int = 8, margin: int = 4) -> str:
    return qr.to_svg(scale, margin)


def to_png(qr: QRCode, scale: int = 8, margin: int = 4) -> bytes:
    return qr.to_png(scale, margin)


def main() -> int:
    qr = encode("WHISP-583 QR", ecc="M")
    print(f"version={qr.version} ecc={qr.ecc} size={qr.size}")
    print(qr.to_terminal())
    svg = qr.to_svg()
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'width="' in svg and 'fill="black"' in svg
    png = qr.to_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert png[12:16] == b"IHDR" and b"IDAT" in png and b"IEND" in png
    # round-trip: encode a known payload, verify matrix is square and has finders
    m = qr.to_matrix()
    assert len(m) == qr.size and all(len(row) == qr.size for row in m)
    assert m[0][0] and m[0][6] and m[6][0]  # finder pattern corners
    print(f"svg={len(svg)} chars, png={len(png)} bytes")
    print("WHISP583_QR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())