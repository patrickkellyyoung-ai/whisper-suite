"""Generate IQ2_XS tables + golden vectors from llama.cpp (ATLAS-331).

* Extracts `iq2xs_grid[512]` and `ksigns_iq2xs[128]` from llama.cpp's
  ggml-common.h, asserts they equal gguf-py's INDEPENDENTLY encoded grid
  (2-bit-mapped hex) and the even-parity rule, then writes them into
  atlas_core/src/quant/iq2_xs.rs between the GENERATED-TABLES markers.
* Writes atlas_core/tests/data/iq2_xs_golden.txt: blocks plus the expected f32
  bit patterns computed by gguf-py's numpy IQ2_XS decoder (an implementation
  separate from both the Rust code and the C reference).

Usage:  python scripts/gen_iq2_xs.py [LLAMA_CPP_DIR]
"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLAMA = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp")
RUST = ROOT / "atlas_core" / "src" / "quant" / "iq2_xs.rs"
GOLDEN = ROOT / "atlas_core" / "tests" / "data" / "iq2_xs_golden.txt"
BEGIN, END = "// @@GENERATED-TABLES-BEGIN@@", "// @@GENERATED-TABLES-END@@"


def table(text: str, name: str, count: int) -> list:
    m = re.search(r"GGML_TABLE_BEGIN\(\w+,\s*%s,\s*\d+\)(.*?)GGML_TABLE_END\(\)" % name, text, re.S)
    assert m, f"{name} not found"
    vals = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", m.group(1))]
    assert len(vals) == count, (name, len(vals))
    return vals


def main() -> int:
    llama = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LLAMA
    sys.path.insert(0, str(llama / "gguf-py"))
    from gguf import quants  # noqa: E402

    header = (llama / "ggml" / "src" / "ggml-common.h").read_text(encoding="utf-8", errors="replace")
    grid = table(header, "iq2xs_grid", 512)
    signs = table(header, "ksigns_iq2xs", 128)
    assert table(header, "kmask_iq2xs", 8) == [1, 2, 4, 8, 16, 32, 64, 128]

    # parity rule and independent grid cross-check
    for i, s in enumerate(signs):
        assert s == (i | ((bin(i).count("1") & 1) << 7)), i
    q = quants.IQ2_XS
    q.init_grid()
    py_grid = np.asarray(q.grid).reshape(512, 8)
    for i, g in enumerate(grid):
        assert list(g.to_bytes(8, "little")) == list(py_grid[i]), f"grid[{i}] differs from gguf-py"
    print("header tables == gguf-py grid (512 entries) and parity rule (128 signs)")

    lines = ["pub const IQ2XS_GRID: [u64; 512] = ["]
    for i in range(0, 512, 4):
        lines.append("    " + ", ".join(f"0x{v:016x}" for v in grid[i:i + 4]) + ",")
    lines.append("];")
    lines.append("")
    lines.append("pub const KSIGNS_IQ2XS: [u8; 128] = [")
    for i in range(0, 128, 16):
        lines.append("    " + ", ".join(f"{v:3d}" for v in signs[i:i + 16]) + ",")
    lines.append("];")
    block = BEGIN + "\n" + "\n".join(lines) + "\n" + END
    src = RUST.read_text(encoding="utf-8")
    a, b = src.index(BEGIN), src.index(END) + len(END)
    RUST.write_text(src[:a] + block + src[b:], encoding="utf-8", newline="\n")

    rng = np.random.default_rng(20261212)
    blocks = []

    def mk(qs, scales, d_bits):
        b = np.zeros(74, dtype=np.uint8)
        b[0:2] = np.frombuffer(np.uint16(d_bits).tobytes(), dtype=np.uint8)
        b[2:66] = np.frombuffer(np.asarray(qs, dtype="<u2").tobytes(), dtype=np.uint8)
        b[66:74] = np.asarray(scales, dtype=np.uint8)
        return b

    D = [0x3C00, 0x3800, 0x4000, 0x2E66, 0x0001, 0x7BFF, 0xBC00, 0x0000, 0x3555, 0xC4D2]
    # 16 blocks sweep every grid index once, signs cycle
    for blk in range(16):
        qs = [((blk * 32 + i) & 511) | (((i * 5 + blk * 3) % 128) << 9) for i in range(32)]
        blocks.append(mk(qs, rng.integers(0, 256, 8), D[blk % len(D)]))
    # 4 blocks sweep every sign index once, grid random
    for blk in range(4):
        qs = [int(rng.integers(0, 512)) | ((blk * 32 + i) << 9) for i in range(32)]
        blocks.append(mk(qs, rng.integers(0, 256, 8), D[(blk + 1) % len(D)]))
    # 16 blocks sweep both nibbles of every scale value
    for blk in range(16):
        sc = [((blk + j) % 16) | (((15 - blk + 3 * j) % 16) << 4) for j in range(8)]
        blocks.append(mk(rng.integers(0, 1 << 16, 32) & 0xFFFF, sc, D[blk % len(D)]))
    # 40 fully random blocks with finite d
    for _ in range(40):
        raw = rng.integers(0, 256, 74, dtype=np.uint8)
        raw[1] &= 0x3F
        blocks.append(raw)

    arr = np.stack(blocks)
    expected = q.dequantize_blocks(arr).astype(np.float32)
    assert expected.shape == (len(blocks), 256)
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    with GOLDEN.open("w", newline="\n") as fh:
        for blk, out in zip(arr, expected):
            fh.write(blk.tobytes().hex() + " " + "".join(f"{int(v):08x}" for v in out.view(np.uint32)) + "\n")
    print(f"wrote {len(blocks)} golden blocks -> {GOLDEN}")
    print(f"tables -> {RUST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
