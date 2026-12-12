//! Direct quantized GEMV for IQ4_XS weights (136B/256) with Q8_K activations (292B/256).

use crate::quant::gemv_q5_k::quantize_q8_k_block;
use crate::quant::q5_legacy::f16_to_f32;

const QK_K: usize = 256;
const IQ4_XS_BLOCK_BYTES: usize = 136;
const Q8_K_BLOCK_BYTES: usize = 292;

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantize a single IQ4_XS block (136 bytes -> 256 f32 values) for reference comparison.
pub fn dequantize_iq4_xs_block(block: &[u8; IQ4_XS_BLOCK_BYTES]) -> [f32; QK_K] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    let mut out = [0.0f32; QK_K];
    for ib in 0..8 {
        let ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let ls_high = ((scales_h >> (2 * ib)) & 3) << 4;
        let ls = (ls_low as i32) | (ls_high as i32);
        let dl = d * ((ls - 32) as f32);

        let q_base = ib * 16;
        let out_base = ib * 32;
        for j in 0..16 {
            let b = qs[q_base + j];
            out[out_base + j] = dl * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
            out[out_base + 16 + j] = dl * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
        }
    }
    out
}

/// Direct quantized dot-product for one IQ4_XS row against one Q8_K vector.
pub fn dot_iq4_xs_q8_k(w_row: &[u8], x_q8: &[u8]) -> Result<f32, String> {
    if w_row.len() % IQ4_XS_BLOCK_BYTES != 0 {
        return Err("w_row length must be a multiple of 136".to_string());
    }
    let nb = w_row.len() / IQ4_XS_BLOCK_BYTES;
    if x_q8.len() != nb * Q8_K_BLOCK_BYTES {
        return Err("x_q8 length mismatch".to_string());
    }

    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wb = &w_row[b * IQ4_XS_BLOCK_BYTES..(b + 1) * IQ4_XS_BLOCK_BYTES];
        let xb = &x_q8[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];

        let d_w = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let scales_h = u16::from_le_bytes([wb[2], wb[3]]);
        let scales_l = &wb[4..8];
        let qs = &wb[8..136];

        let d_x = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
        let q8 = &xb[4..260];

        let mut block_sum = 0.0f32;
        for ib in 0..8 {
            let ls_low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
            let ls_high = ((scales_h >> (2 * ib)) & 3) << 4;
            let ls = ((ls_low as i32) | (ls_high as i32)) - 32;

            let q_base = ib * 16;
            let x_base = ib * 32;
            let mut dot_i32: i32 = 0;
            for j in 0..16 {
                let byte = qs[q_base + j];
                let w0 = KVALUES_IQ4NL[(byte & 0x0F) as usize] as i32;
                let w1 = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                let x0 = (q8[x_base + j] as i8) as i32;
                let x1 = (q8[x_base + 16 + j] as i8) as i32;
                dot_i32 += w0 * x0 + w1 * x1;
            }
            block_sum += (ls as f32) * (dot_i32 as f32);
        }
        sumf += d_w * d_x * block_sum;
    }
    Ok(sumf)
}

/// Execute IQ4_XS x Q8_K GEMV across `rows` rows of width `k`.
pub fn gemv_iq4_xs_q8_k(
    w_iq4_xs: &[u8],
    x_q8_k: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    if k % QK_K != 0 {
        return Err("k must be a multiple of 256".to_string());
    }
    let row_bytes = (k / QK_K) * IQ4_XS_BLOCK_BYTES;
    if w_iq4_xs.len() != rows * row_bytes {
        return Err("w_iq4_xs length mismatch".to_string());
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        out.push(dot_iq4_xs_q8_k(
            &w_iq4_xs[r * row_bytes..(r + 1) * row_bytes],
            x_q8_k,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemv_iq4_xs_matches_f32_reference() {
        let rows = 4usize;
        let k = 256usize;
        let mut w_iq4 = vec![0u8; rows * IQ4_XS_BLOCK_BYTES];
        for r in 0..rows {
            let blk = &mut w_iq4[r * IQ4_XS_BLOCK_BYTES..(r + 1) * IQ4_XS_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
            blk[2..4].copy_from_slice(&0x5555u16.to_le_bytes());
            for i in 0..4 {
                blk[4 + i] = ((i * 3 + r + 1) & 0xFF) as u8;
            }
            for i in 0..128 {
                blk[8 + i] = ((i * 11 + r * 7) & 0xFF) as u8;
            }
        }

        let mut x_f32 = [0.0f32; QK_K];
        for i in 0..QK_K {
            x_f32[i] = ((i % 16) as f32 + 1.0) * 0.1;
        }
        let x_q8 = quantize_q8_k_block(&x_f32);
        let d_x = f32::from_le_bytes([x_q8[0], x_q8[1], x_q8[2], x_q8[3]]);
        let x_dequant: Vec<f32> = x_q8[4..260]
            .iter()
            .map(|&b| ((b as i8) as f32) * d_x)
            .collect();

        let got = gemv_iq4_xs_q8_k(&w_iq4, &x_q8, rows, k).unwrap();
        for r in 0..rows {
            let blk: &[u8; IQ4_XS_BLOCK_BYTES] =
                w_iq4[r * IQ4_XS_BLOCK_BYTES..(r + 1) * IQ4_XS_BLOCK_BYTES].try_into().unwrap();
            let w_f32 = dequantize_iq4_xs_block(blk);
            let expected: f32 = w_f32.iter().zip(x_dequant.iter()).map(|(a, b)| a * b).sum();
            let rel_err = (got[r] - expected).abs() / expected.abs().max(1e-6);
            assert!(
                rel_err < 1e-3,
                "Row {r}: got={} expected={} rel_err={rel_err}",
                got[r],
                expected
            );
        }
    }
}
