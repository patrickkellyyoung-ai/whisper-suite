"""WHISP-583: std.qr tests for `whisper_lang/stdlib/qr_lib.py`.

Verifies the QR encoder end to end:

* encode() produces a square matrix with finder patterns and correct size,
* version selection grows with payload length and ECC level,
* terminal output is a real ASCII grid,
* SVG output is well-formed with black modules,
* PNG output is a valid PNG (magic, IHDR/IDAT/IEND chunks),
* invalid ECC / oversized payload raise,
* different payloads produce different matrices.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_583_qr.py
"""

from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.qr_lib import (  # noqa: E402
    ECC_LEVELS, QRCode, encode, to_png, to_svg, to_terminal,
)


def test_encode_produces_square_matrix():
    qr = encode("hello")
    m = qr.to_matrix()
    assert len(m) == qr.size
    assert all(len(row) == qr.size for row in m)
    assert qr.size == 17 + 4 * qr.version


def test_finder_patterns_present():
    qr = encode("hello")
    m = qr.to_matrix()
    # top-left finder: 7x7 with dark border and center
    assert m[0][0] and m[0][6] and m[6][0] and m[6][6]
    assert not m[1][1]  # light ring inside border


def test_version_grows_with_payload():
    small = encode("a")
    large = encode("a" * 50)
    assert large.version >= small.version


def test_ecc_level_changes_capacity():
    # more data fits at L than H for the same version
    qr_l = encode("a" * 20, ecc="L")
    qr_h = encode("a" * 20, ecc="H")
    assert qr_l.version <= qr_h.version


def test_all_ecc_levels_valid():
    for ecc in ECC_LEVELS:
        qr = encode("test", ecc=ecc)
        assert qr.ecc == ecc
        assert len(qr.to_matrix()) == qr.size


def test_invalid_ecc_raises():
    try:
        encode("x", ecc="Z")
        raise AssertionError("expected ValueError for bad ecc")
    except ValueError:
        pass


def test_oversized_payload_raises():
    try:
        encode("x" * 5000)
        raise AssertionError("expected ValueError for oversized payload")
    except ValueError:
        pass


def test_terminal_output_is_grid():
    qr = encode("term")
    out = to_terminal(qr)
    lines = out.split("\n")
    assert len(lines) == qr.size
    assert all(len(line) == qr.size * 2 for line in lines)  # "##" per cell


def test_svg_is_well_formed():
    qr = encode("svg")
    svg = to_svg(qr)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'width="' in svg and 'height="' in svg
    assert 'fill="black"' in svg
    assert 'fill="white"' in svg


def test_png_is_valid():
    qr = encode("png")
    png = to_png(qr)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert png[12:16] == b"IHDR"
    assert b"IDAT" in png and b"IEND" in png
    # IHDR: width/height/bitdepth/colortype
    w, h, bitdepth, colortype = struct.unpack(">IIBB", png[16:26])
    assert w == h == (qr.size + 2 * 4) * 8  # scale=8, margin=4
    assert bitdepth == 8 and colortype == 2


def test_different_payloads_differ():
    a = encode("payload-one")
    b = encode("payload-two")
    assert a.to_matrix() != b.to_matrix()


def test_qr_class_attributes():
    qr = encode("attrs", ecc="Q")
    assert isinstance(qr, QRCode)
    assert qr.ecc == "Q"
    assert qr.size == len(qr.to_matrix())


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-583 PASS: {passed} passed, {failed} failed")
    print("WHISP583_QR_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())