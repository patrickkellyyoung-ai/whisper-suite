"""SILICON-032 acceptance: IQ3_XXS/IQ3_S grid dequantize CUDA kernels vs CPU mirrors."""
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from atlas.silicon.kernels.iq3_cu import (  # noqa: E402
    IQ3_S_BLOCK_BYTES, IQ3_XXS_BLOCK_BYTES, dequantize_iq3_s, dequantize_iq3_xxs,
    gemv_iq3_s_f32, gemv_iq3_xxs_f32,
)

GRID4 = [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]


def _xxs_block(rng, d=0.05):
    blk = bytearray(rng.integers(0, 256, 98, dtype=np.uint8))
    blk[0:2] = struct.pack("<e", d)
    return bytes(blk)


def _iq3s_block(rng, d=0.05):
    blk = bytearray(rng.integers(0, 256, 110, dtype=np.uint8))
    blk[0:2] = struct.pack("<e", d)
    return bytes(blk)


def _xxs_expected(block: bytes) -> np.ndarray:
    """Independent mirror of the XXS layout math (from the format spec)."""
    d = float(np.frombuffer(block[0:2], dtype=np.float16)[0])
    out = np.zeros(256)
    y = 0
    for ib32 in range(8):
        aux = int.from_bytes(block[66 + ib32 * 4: 66 + ib32 * 4 + 4], "little")
        db = d * (0.5 + ((aux >> 28) & 0xF) * 0.5)
        for l in range(4):
            g1 = block[2 + ib32 * 8 + 2 * l] & 0x0F
            g2 = block[2 + ib32 * 8 + 2 * l + 1] & 0x0F
            sign_bits = (aux >> (7 * l)) & 0x7F
            for j in range(4):
                s1 = -1.0 if (sign_bits >> j) & 1 else 1.0
                out[y] = db * GRID4[g1 & 3] * s1
                y += 1
            for j in range(4):
                s2 = -1.0 if (sign_bits >> (j + 3)) & 1 else 1.0
                out[y] = db * GRID4[g2 & 3] * s2
                y += 1
    return out.astype(np.float32)


def _iq3s_expected(block: bytes) -> np.ndarray:
    """Independent mirror of the IQ3_S layout (cuda_iq23 semantics)."""
    d = float(np.frombuffer(block[0:2], dtype=np.float16)[0])
    qs, qh, signs, scales = block[2:66], block[66:74], block[74:106], block[106:110]
    out = np.zeros(256)
    for ib32 in range(8):
        sc4 = (scales[ib32 // 2] >> (4 * (ib32 % 2))) & 0x0F
        db = d * (1.0 + 2.0 * sc4)
        for l in range(4):
            idx0 = qs[ib32 * 8 + 2 * l] | (((qh[ib32] >> (2 * l)) & 1) << 8)
            idx1 = qs[ib32 * 8 + 2 * l + 1] | (((qh[ib32] >> (2 * l + 1)) & 1) << 8)
            sb = signs[ib32 * 4 + l]
            for j in range(4):
                g0 = float(((idx0 >> (2 * j)) & 3) * 2 + 1)
                g1 = float(((idx1 >> (2 * j)) & 3) * 2 + 1)
                s0 = -1.0 if (sb >> j) & 1 else 1.0
                s1 = -1.0 if (sb >> (j + 4)) & 1 else 1.0
                out[ib32 * 32 + l * 8 + j] = db * g0 * s0
                out[ib32 * 32 + l * 8 + 4 + j] = db * g1 * s1
    return out.astype(np.float32)


def test_block_size_constants():
    assert IQ3_XXS_BLOCK_BYTES == 98 and IQ3_S_BLOCK_BYTES == 110


def test_xxs_cpu_matches_independent_mirror():
    rng = np.random.default_rng(32)
    blocks = b"".join(_xxs_block(rng) for _ in range(3))
    got = dequantize_iq3_xxs(torch.frombuffer(bytearray(blocks), dtype=torch.uint8), 3)
    want = np.concatenate([_xxs_expected(blocks[i * 98:(i + 1) * 98]) for i in range(3)])
    assert float(np.max(np.abs(got.numpy() - want))) < 1e-6


def test_xxs_hand_checked_spot_values():
    blk = bytearray(98)
    blk[0:2] = struct.pack("<e", 0.5)
    # aux32 for ib32=0: ls nibble (=2) at bits 28..31, sign_bits l=0 has bit0 set.
    aux = (2 << 28) | 0b0000001
    blk[66:70] = struct.pack("<I", aux)
    blk[2] = 0x01  # g1 grid idx 1 -> -1/3, sign bit0 set -> negated
    blk[3] = 0x02  # g2 grid idx 2 -> +1/3
    got = dequantize_iq3_xxs(torch.frombuffer(bytes(blk), dtype=torch.uint8), 1).numpy()
    db = 0.5 * (0.5 + 2 * 0.5)  # 0.75
    assert abs(float(got[0]) - db * (-1 / 3) * -1.0) < 1e-6
    assert abs(float(got[4]) - db * (1 / 3)) < 1e-6


def test_iq3s_cpu_matches_independent_mirror():
    rng = np.random.default_rng(33)
    blocks = b"".join(_iq3s_block(rng) for _ in range(2))
    got = dequantize_iq3_s(torch.frombuffer(bytearray(blocks), dtype=torch.uint8), 2)
    want = np.concatenate([_iq3s_expected(blocks[i * 110:(i + 1) * 110]) for i in range(2)])
    assert float(np.max(np.abs(got.numpy() - want))) < 1e-5


def test_iq3s_hand_checked_spot_values():
    blk = bytearray(110)
    blk[0:2] = struct.pack("<e", 0.25)
    # scales all zero -> db = d * 1 = 0.25; qs zero -> g=1; signs[0] bit0 set.
    blk[74] = 0b00000001
    got = dequantize_iq3_s(torch.frombuffer(bytes(blk), dtype=torch.uint8), 1).numpy()
    assert abs(float(got[0]) - (-0.25)) < 1e-7
    assert abs(float(got[1]) - 0.25) < 1e-7
    assert abs(float(got[4]) - 0.25) < 1e-7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this host")
def test_cuda_xxs_dequantize_and_gemv_match_cpu():
    rng = np.random.default_rng(34)
    rows, k = 6, 512
    blocks = b"".join(_xxs_block(rng) for _ in range(rows * (k // 256)))
    raw = torch.frombuffer(bytearray(blocks), dtype=torch.uint8).cuda(0)
    got = dequantize_iq3_xxs(raw, rows * (k // 256)).cpu().numpy()
    want = np.concatenate([_xxs_expected(blocks[i * 98:(i + 1) * 98])
                           for i in range(rows * (k // 256))])
    assert float(np.max(np.abs(got - want))) < 1e-5

    x = torch.from_numpy(rng.standard_normal(k).astype(np.float32)).cuda(0)
    y_gpu = gemv_iq3_xxs_f32(raw, x, rows, k).cpu().numpy()
    y_cpu = want.reshape(rows, k) @ x.cpu().numpy()
    assert float(np.max(np.abs(y_gpu - y_cpu))) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this host")
def test_cuda_iq3s_dequantize_and_gemv_match_cpu():
    rng = np.random.default_rng(35)
    rows, k = 5, 512
    blocks = b"".join(_iq3s_block(rng) for _ in range(rows * (k // 256)))
    raw = torch.frombuffer(bytearray(blocks), dtype=torch.uint8).cuda(0)
    got = dequantize_iq3_s(raw, rows * (k // 256)).cpu().numpy()
    want = np.concatenate([_iq3s_expected(blocks[i * 110:(i + 1) * 110])
                           for i in range(rows * (k // 256))])
    diff = float(np.max(np.abs(got - want)))
    print(f"[SILICON-032] iq3_s cuda dequant max_diff={diff:.2e}")
    assert diff < 1e-5

    x = torch.from_numpy(rng.standard_normal(k).astype(np.float32)).cuda(0)
    y_gpu = gemv_iq3_s_f32(raw, x, rows, k).cpu().numpy()
    y_cpu = want.reshape(rows, k) @ x.cpu().numpy()
    assert float(np.max(np.abs(y_gpu - y_cpu))) < 1e-3


def test_no_llama_usage_in_iq3_module():
    text = (ROOT / "atlas" / "silicon" / "kernels" / "iq3_cu.py").read_text(encoding="utf-8")
    usage = re.compile(r"llama_cpp|import\s+llama|from\s+llama|ctypes.*llama|"
                       r"subprocess.*llama|Popen.*llama", re.I)
    code = [l for l in text.splitlines()
            if not l.strip().startswith("#") and not l.strip().startswith('"""')]
    assert not [l for l in code if usage.search(l)]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-032 PASS: IQ3_XXS/IQ3_S grid dequantize + GEMV verified on CUDA")
    raise SystemExit(rc)
