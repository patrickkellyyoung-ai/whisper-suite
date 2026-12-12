//! Quantized GEMV kernels for IQ3_S (110B/256) and IQ3_XXS (98B/256) super-blocks.

use crate::quant::iq3_s::dequantize_iq3_s_block;
use crate::quant::q5_legacy::f16_to_f32;

const QK_K: usize = 256;
const IQ3_S_BLOCK_BYTES: usize = 110;
const IQ3_XXS_BLOCK_BYTES: usize = 98;
const Q8_K_BLOCK_BYTES: usize = 292;

/// Dequantize a single IQ3_XXS super-block (98 bytes -> 256 f32 values).
pub fn dequantize_iq3_xxs_block(block: &[u8; IQ3_XXS_BLOCK_BYTES]) -> [f32; QK_K] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    let scales_and_signs = &block[66..98];

    let mut out = [0.0f32; QK_K];
    for ib32 in 0..8 {
        let aux32 = u32::from_le_bytes([
            scales_and_signs[ib32 * 4],
            scales_and_signs[ib32 * 4 + 1],
            scales_and_signs[ib32 * 4 + 2],
            scales_and_signs[ib32 * 4 + 3],
        ]);
        let sc4 = (aux32 >> 28) & 0x0F;
        let db = d * (0.5 + (sc4 as f32));

        for l in 0..4 {
            let idx0 = qs[ib32 * 8 + l * 2];
            let idx1 = qs[ib32 * 8 + l * 2 + 1];
            for j in 0..4 {
                let g0 = (((idx0 >> (j * 2)) & 3) * 2 + 1) as f32;
                let g1 = (((idx1 >> (j * 2)) & 3) * 2 + 1) as f32;
                let s0 = if ((aux32 >> (l * 7 + j)) & 1) != 0 { -1.0f32 } else { 1.0f32 };
                let s1 = if ((aux32 >> ((l * 7 + 4 + j) % 28)) & 1) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j] = db * g0 * s0;
                out[ib32 * 32 + l * 8 + 4 + j] = db * g1 * s1;
            }
        }
    }
    out
}

fn dequant_q8_k_vec(x_q8_k: &[u8], nb: usize) -> Result<Vec<f32>, String> {
    if x_q8_k.len() != nb * Q8_K_BLOCK_BYTES {
        return Err("x_q8_k length mismatch".to_string());
    }
    let mut out = Vec::with_capacity(nb * QK_K);
    for b in 0..nb {
        let xb = &x_q8_k[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];
        let d_x = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
        for &q in &xb[4..260] {
            out.push(((q as i8) as f32) * d_x);
        }
    }
    Ok(out)
}

/// Execute IQ3_S x Q8_K GEMV across `rows` rows of width `k`.
pub fn gemv_iq3_s_q8_k(
    w_iq3_s: &[u8],
    x_q8_k: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    if k % QK_K != 0 {
        return Err("k must be a multiple of 256".to_string());
    }
    let nb = k / QK_K;
    let row_bytes = nb * IQ3_S_BLOCK_BYTES;
    if w_iq3_s.len() != rows * row_bytes {
        return Err("w_iq3_s length mismatch".to_string());
    }
    let x_vec = dequant_q8_k_vec(x_q8_k, nb)?;

    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let off = r * row_bytes + b * IQ3_S_BLOCK_BYTES;
            let blk: &[u8; IQ3_S_BLOCK_BYTES] = w_iq3_s[off..off + IQ3_S_BLOCK_BYTES].try_into().unwrap();
            let w_dec = dequantize_iq3_s_block(blk);
            let x_blk = &x_vec[b * QK_K..(b + 1) * QK_K];
            for i in 0..QK_K {
                acc += w_dec[i] * x_blk[i];
            }
        }
        out.push(acc);
    }
    Ok(out)
}

/// Execute IQ3_XXS x Q8_K GEMV across `rows` rows of width `k`.
pub fn gemv_iq3_xxs_q8_k(
    w_iq3_xxs: &[u8],
    x_q8_k: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    if k % QK_K != 0 {
        return Err("k must be a multiple of 256".to_string());
    }
    let nb = k / QK_K;
    let row_bytes = nb * IQ3_XXS_BLOCK_BYTES;
    if w_iq3_xxs.len() != rows * row_bytes {
        return Err("w_iq3_xxs length mismatch".to_string());
    }
    let x_vec = dequant_q8_k_vec(x_q8_k, nb)?;

    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let off = r * row_bytes + b * IQ3_XXS_BLOCK_BYTES;
            let blk: &[u8; IQ3_XXS_BLOCK_BYTES] =
                w_iq3_xxs[off..off + IQ3_XXS_BLOCK_BYTES].try_into().unwrap();
            let w_dec = dequantize_iq3_xxs_block(blk);
            let x_blk = &x_vec[b * QK_K..(b + 1) * QK_K];
            for i in 0..QK_K {
                acc += w_dec[i] * x_blk[i];
            }
        }
        out.push(acc);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::gemv_q5_k::quantize_q8_k_block;

    #[test]
    fn test_gemv_iq3_s_and_xxs_match_f32() {
        let rows = 2usize;
        let k = 256usize;
        let mut x_f32 = [0.0f32; QK_K];
        for i in 0..QK_K {
            x_f32[i] = ((i % 16) as f32 + 1.0) * 0.05;
        }
        let x_q8 = quantize_q8_k_block(&x_f32);
        let x_deq = dequant_q8_k_vec(&x_q8, 1).unwrap();

        let mut w_s = vec![0u8; rows * IQ3_S_BLOCK_BYTES];
        let mut w_xxs = vec![0u8; rows * IQ3_XXS_BLOCK_BYTES];
        for r in 0..rows {
            let bs = &mut w_s[r * IQ3_S_BLOCK_BYTES..(r + 1) * IQ3_S_BLOCK_BYTES];
            bs[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
            for i in 2..IQ3_S_BLOCK_BYTES {
                bs[i] = ((i * 13 + r * 7) & 0xFF) as u8;
            }
            let bx = &mut w_xxs[r * IQ3_XXS_BLOCK_BYTES..(r + 1) * IQ3_XXS_BLOCK_BYTES];
            bx[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
            for i in 2..IQ3_XXS_BLOCK_BYTES {
                bx[i] = ((i * 17 + r * 11) & 0xFF) as u8;
            }
        }

        let got_s = gemv_iq3_s_q8_k(&w_s, &x_q8, rows, k).unwrap();
        let got_xxs = gemv_iq3_xxs_q8_k(&w_xxs, &x_q8, rows, k).unwrap();

        for r in 0..rows {
            let bs: &[u8; IQ3_S_BLOCK_BYTES] =
                w_s[r * IQ3_S_BLOCK_BYTES..(r + 1) * IQ3_S_BLOCK_BYTES].try_into().unwrap();
            let ws = dequantize_iq3_s_block(bs);
            let exp_s: f32 = ws.iter().zip(x_deq.iter()).map(|(a, b)| a * b).sum();
            let rel_s = (got_s[r] - exp_s).abs() / exp_s.abs().max(1e-6);
            assert!(rel_s < 2e-3, "IQ3_S row {r} rel_err={rel_s}");

            let bx: &[u8; IQ3_XXS_BLOCK_BYTES] =
                w_xxs[r * IQ3_XXS_BLOCK_BYTES..(r + 1) * IQ3_XXS_BLOCK_BYTES].try_into().unwrap();
            let wx = dequantize_iq3_xxs_block(bx);
            let exp_x: f32 = wx.iter().zip(x_deq.iter()).map(|(a, b)| a * b).sum();
            let rel_x = (got_xxs[r] - exp_x).abs() / exp_x.abs().max(1e-6);
            assert!(rel_x < 2e-3, "IQ3_XXS row {r} rel_err={rel_x}");
        }
    }
}
