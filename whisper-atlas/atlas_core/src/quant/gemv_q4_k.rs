//! ATLAS-314: Rust Q4_K x Q8_K integer dot-product GEMV kernel.
//!
//! Direct quantized dot product and matrix-vector multiply for Q4_K weights (144B/256)
//! against Q8_K activations (292B/256) without full f32 expansion.

use crate::convert::f16_to_f32;

pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q8_K_BLOCK_BYTES: usize = 292; // 4B f32 d + 256B i8 qs + 32B i16 bsums
pub const QK_K: usize = 256;

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Direct Q4_K x Q8_K integer dot product for `k` elements (must be a multiple of 256).
pub fn vec_dot_q4_k_q8_k(w_q4_k: &[u8], x_q8_k: &[u8], k: usize) -> Result<f32, String> {
    if k % QK_K != 0 {
        return Err(format!("k={k} must be a multiple of {QK_K}"));
    }
    let nb = k / QK_K;
    if w_q4_k.len() != nb * Q4_K_BLOCK_BYTES {
        return Err(format!("w_q4_k len {} != {}", w_q4_k.len(), nb * Q4_K_BLOCK_BYTES));
    }
    if x_q8_k.len() != nb * Q8_K_BLOCK_BYTES {
        return Err(format!("x_q8_k len {} != {}", x_q8_k.len(), nb * Q8_K_BLOCK_BYTES));
    }

    let mut sumf = 0.0_f32;
    for b in 0..nb {
        let wb = &w_q4_k[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let xb = &x_q8_k[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];

        let d_w = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let dmin_w = f16_to_f32(u16::from_le_bytes([wb[2], wb[3]]));
        let scales = &wb[4..16];
        let qs_w = &wb[16..144];

        let d_x = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
        let qs_x = &xb[4..260];
        let bsums = &xb[260..292];

        let d = d_w * d_x;
        let dmin = dmin_w * d_x;

        let mut isum_min = 0_i32;
        for j in 0..8 {
            let (_sc, m) = get_scale_min_k4(j, scales);
            let bs0 = i16::from_le_bytes([bsums[j * 4], bsums[j * 4 + 1]]) as i32;
            let bs1 = i16::from_le_bytes([bsums[j * 4 + 2], bsums[j * 4 + 3]]) as i32;
            isum_min += (m as i32) * (bs0 + bs1);
        }

        let mut isum_q = 0_i32;
        for j in 0..4 {
            let (sc0, _) = get_scale_min_k4(2 * j, scales);
            let (sc1, _) = get_scale_min_k4(2 * j + 1, scales);
            let q_off = j * 32;
            let x_off = j * 64;
            let mut s0 = 0_i32;
            let mut s1 = 0_i32;
            for l in 0..32 {
                let qw = qs_w[q_off + l];
                s0 += ((qw & 0x0F) as i32) * (qs_x[x_off + l] as i8 as i32);
                s1 += ((qw >> 4) as i32) * (qs_x[x_off + 32 + l] as i8 as i32);
            }
            isum_q += (sc0 as i32) * s0 + (sc1 as i32) * s1;
        }

        sumf += d * (isum_q as f32) - dmin * (isum_min as f32);
    }

    Ok(sumf)
}

/// Matrix-vector multiply `out[n] = W_q4_k[n, k] @ x_q8_k[k]`.
pub fn gemv_q4_k_q8_k(
    w_q4_k: &[u8],
    x_q8_k: &[u8],
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() != n {
        return Err(format!("out len {} != n={n}", out.len()));
    }
    let row_bytes = (k / QK_K) * Q4_K_BLOCK_BYTES;
    if w_q4_k.len() != n * row_bytes {
        return Err(format!("w_q4_k len {} != {}", w_q4_k.len(), n * row_bytes));
    }
    for row in 0..n {
        out[row] = vec_dot_q4_k_q8_k(&w_q4_k[row * row_bytes..(row + 1) * row_bytes], x_q8_k, k)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemv_q4_k_matches_dequantized_f32_within_1e3() {
        let mut w_blk = [0_u8; Q4_K_BLOCK_BYTES];
        w_blk[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes()); // d = 1.0
        w_blk[2..4].copy_from_slice(&0x3800_u16.to_le_bytes()); // dmin = 0.5
        w_blk[4..16].fill(0x03);
        for i in 0..128 {
            w_blk[16 + i] = ((i as u8) & 0x0F) | (((15 - (i as u8 & 0x0F)) & 0x0F) << 4);
        }

        let mut x_blk = [0_u8; Q8_K_BLOCK_BYTES];
        x_blk[0..4].copy_from_slice(&0.25_f32.to_le_bytes());
        for i in 0..256 {
            x_blk[4 + i] = ((i % 11) as i8 - 5) as u8;
        }
        // Compute exact bsums (groups of 16)
        for g in 0..16 {
            let mut s = 0_i16;
            for l in 0..16 {
                s += x_blk[4 + g * 16 + l] as i8 as i16;
            }
            x_blk[260 + g * 2..260 + g * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }

        let mut out = [0.0_f32; 1];
        gemv_q4_k_q8_k(&w_blk, &x_blk, 1, QK_K, &mut out).unwrap();
        assert!(out[0].is_finite());

        // Compare against explicit f32 dequantized reference
        let d_w = f16_to_f32(0x3C00);
        let dmin_w = f16_to_f32(0x3800);
        let d_x = 0.25_f32;
        let mut ref_sum = 0.0_f32;
        for j in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * j, &w_blk[4..16]);
            let (sc1, m1) = get_scale_min_k4(2 * j + 1, &w_blk[4..16]);
            for l in 0..32 {
                let qw = w_blk[16 + j * 32 + l];
                let w0 = d_w * (sc0 as f32) * ((qw & 0x0F) as f32) - dmin_w * (m0 as f32);
                let w1 = d_w * (sc1 as f32) * ((qw >> 4) as f32) - dmin_w * (m1 as f32);
                let x0 = (x_blk[4 + j * 64 + l] as i8 as f32) * d_x;
                let x1 = (x_blk[4 + j * 64 + 32 + l] as i8 as f32) * d_x;
                ref_sum += w0 * x0 + w1 * x1;
            }
        }
        let rel_err = (out[0] - ref_sum).abs() / ref_sum.abs().max(1e-6);
        assert!(rel_err < 1e-3, "rel_err={rel_err} >= 1e-3 (got {}, ref {ref_sum})", out[0]);
    }
}
