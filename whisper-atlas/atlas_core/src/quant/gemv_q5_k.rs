//! Direct quantized GEMV for Q5_K weights (176B/256) with Q8_K activations (292B/256).

use crate::quant::q5_legacy::f16_to_f32;

const QK_K: usize = 256;
const Q5_K_BLOCK_BYTES: usize = 176;
const Q8_K_BLOCK_BYTES: usize = 292;

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize a single Q5_K block (176 bytes -> 256 f32 values) for reference comparison.
pub fn dequantize_q5_k_block(block: &[u8; Q5_K_BLOCK_BYTES]) -> [f32; QK_K] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut out = [0.0f32; QK_K];
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;

    for j in 0..4 {
        let ql = &qs[j * 32..(j + 1) * 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);

        for l in 0..32 {
            let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[j * 64 + l] = d1 * (((ql[l] & 0x0F) + h1) as f32) - min1;
            out[j * 64 + 32 + l] = d2 * (((ql[l] >> 4) + h2) as f32) - min2;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    out
}

/// Quantize 256 f32 values into a Q8_K block (292 bytes: f32 d, 256 i8 qs, 16 i16 bsums).
pub fn quantize_q8_k_block(x: &[f32; QK_K]) -> [u8; Q8_K_BLOCK_BYTES] {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let d = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let inv_d = 1.0 / d;

    let mut out = [0u8; Q8_K_BLOCK_BYTES];
    out[0..4].copy_from_slice(&d.to_le_bytes());

    for b in 0..16 {
        let mut bsum: i32 = 0;
        for i in 0..16 {
            let idx = b * 16 + i;
            let q = (x[idx] * inv_d).round().clamp(-127.0, 127.0) as i8;
            out[4 + idx] = q as u8;
            bsum += q as i32;
        }
        let bsum_i16 = bsum as i16;
        out[260 + b * 2..260 + b * 2 + 2].copy_from_slice(&bsum_i16.to_le_bytes());
    }
    out
}

/// Direct quantized dot-product for one Q5_K row against one Q8_K vector.
pub fn dot_q5_k_q8_k(w_row: &[u8], x_q8: &[u8]) -> Result<f32, String> {
    if w_row.len() % Q5_K_BLOCK_BYTES != 0 {
        return Err("w_row length must be a multiple of 176".to_string());
    }
    let nb = w_row.len() / Q5_K_BLOCK_BYTES;
    if x_q8.len() != nb * Q8_K_BLOCK_BYTES {
        return Err("x_q8 length mismatch".to_string());
    }

    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wb = &w_row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
        let xb = &x_q8[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];

        let d_w = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let dmin_w = f16_to_f32(u16::from_le_bytes([wb[2], wb[3]]));
        let scales = &wb[4..16];
        let qh = &wb[16..48];
        let qs = &wb[48..176];

        let d_x = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
        let q8 = &xb[4..260];

        let dall = d_w * d_x;
        let dmin = dmin_w * d_x;

        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;

        for j in 0..4 {
            let ql = &qs[j * 32..(j + 1) * 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);

            let mut dot1: i32 = 0;
            let mut sum_x1: i32 = 0;
            let mut dot2: i32 = 0;
            let mut sum_x2: i32 = 0;

            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16i32 } else { 0i32 };
                let h2 = if (qh[l] & u2) != 0 { 16i32 } else { 0i32 };
                let w1 = ((ql[l] & 0x0F) as i32) + h1;
                let w2 = ((ql[l] >> 4) as i32) + h2;
                let x1 = (q8[j * 64 + l] as i8) as i32;
                let x2 = (q8[j * 64 + 32 + l] as i8) as i32;
                dot1 += w1 * x1;
                sum_x1 += x1;
                dot2 += w2 * x2;
                sum_x2 += x2;
            }

            sumf += dall * (sc1 as f32) * (dot1 as f32) - dmin * (m1 as f32) * (sum_x1 as f32);
            sumf += dall * (sc2 as f32) * (dot2 as f32) - dmin * (m2 as f32) * (sum_x2 as f32);

            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(sumf)
}

/// Execute Q5_K x Q8_K GEMV across `rows` rows of width `k`.
pub fn gemv_q5_k_q8_k(
    w_q5_k: &[u8],
    x_q8_k: &[u8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    if k % QK_K != 0 {
        return Err("k must be a multiple of 256".to_string());
    }
    let row_bytes = (k / QK_K) * Q5_K_BLOCK_BYTES;
    if w_q5_k.len() != rows * row_bytes {
        return Err("w_q5_k length mismatch".to_string());
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        out.push(dot_q5_k_q8_k(&w_q5_k[r * row_bytes..(r + 1) * row_bytes], x_q8_k)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemv_q5_k_matches_f32_reference() {
        let rows = 4usize;
        let k = 256usize;
        let mut w_q5 = vec![0u8; rows * Q5_K_BLOCK_BYTES];
        for r in 0..rows {
            let blk = &mut w_q5[r * Q5_K_BLOCK_BYTES..(r + 1) * Q5_K_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
            blk[2..4].copy_from_slice(&0x3000u16.to_le_bytes()); // dmin = 0.125
            for i in 0..12 {
                blk[4 + i] = ((i + r * 3) % 15 + 1) as u8;
            }
            for i in 0..32 {
                blk[16 + i] = ((i * 7 + r) & 0xFF) as u8;
            }
            for i in 0..128 {
                blk[48 + i] = ((i * 13 + r * 5) & 0xFF) as u8;
            }
        }

        let mut x_f32 = [0.0f32; QK_K];
        for i in 0..QK_K {
            x_f32[i] = ((i % 16) as f32 + 1.0) * 0.1;
        }
        let x_q8 = quantize_q8_k_block(&x_f32);

        let got = gemv_q5_k_q8_k(&w_q5, &x_q8, rows, k).unwrap();
        for r in 0..rows {
            let blk: &[u8; Q5_K_BLOCK_BYTES] =
                w_q5[r * Q5_K_BLOCK_BYTES..(r + 1) * Q5_K_BLOCK_BYTES].try_into().unwrap();
            let w_f32 = dequantize_q5_k_block(blk);
            let expected: f32 = w_f32.iter().zip(x_f32.iter()).map(|(a, b)| a * b).sum();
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
