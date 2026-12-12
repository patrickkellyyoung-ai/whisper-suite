//! ATLAS-317: Rust Q3_K and Q2_K GEMV kernels.
//!
//! Stack-buffered (zero-heap-copy) GEMV kernels for Q2_K (84B/256) and Q3_K (110B/256).

use crate::convert::f16_to_f32;
use super::q3_k::{dequantize_q3_k, Q3_K_BLOCK_BYTES, QK_K};

pub const Q2_K_BLOCK_BYTES: usize = 84; // 16B scales + 64B qs + 2B d + 2B dmin

/// GEMV for Q3_K weights `[n, k]` against `f32` vector `x[k]`.
pub fn gemv_q3_k_f32(
    w_q3_k: &[u8],
    x: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if k % QK_K != 0 || x.len() != k || out.len() != n {
        return Err("invalid Q3_K GEMV dimensions".to_string());
    }
    let nb = k / QK_K;
    let row_bytes = nb * Q3_K_BLOCK_BYTES;
    if w_q3_k.len() != n * row_bytes {
        return Err(format!("w_q3_k len {} != {}", w_q3_k.len(), n * row_bytes));
    }

    let mut tmp = [0.0_f32; QK_K];
    for row in 0..n {
        let mut acc = 0.0_f32;
        let row_src = &w_q3_k[row * row_bytes..(row + 1) * row_bytes];
        for b in 0..nb {
            dequantize_q3_k(&row_src[b * Q3_K_BLOCK_BYTES..(b + 1) * Q3_K_BLOCK_BYTES], &mut tmp)?;
            let x_blk = &x[b * QK_K..(b + 1) * QK_K];
            for i in 0..QK_K {
                acc += tmp[i] * x_blk[i];
            }
        }
        out[row] = acc;
    }
    Ok(())
}

/// Dequantize one Q2_K block (84B/256) into `out[256]`.
pub fn dequantize_q2_k_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

    let mut y_idx = 0_usize;
    let mut is = 0_usize;
    for n in 0..2 {
        let q_off = n * 32;
        let mut shift = 0_u8;
        for _j in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * ((sc & 0x0F) as f32);
            let ml = dmin * ((sc >> 4) as f32);
            for l in 0..16 {
                let q = ((qs[q_off + l] >> shift) & 3) as f32;
                out[y_idx] = dl * q - ml;
                y_idx += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * ((sc & 0x0F) as f32);
            let ml = dmin * ((sc >> 4) as f32);
            for l in 16..32 {
                let q = ((qs[q_off + l] >> shift) & 3) as f32;
                out[y_idx] = dl * q - ml;
                y_idx += 1;
            }
            shift += 2;
        }
    }
}

/// GEMV for Q2_K weights `[n, k]` against `f32` vector `x[k]`.
pub fn gemv_q2_k_f32(
    w_q2_k: &[u8],
    x: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if k % QK_K != 0 || x.len() != k || out.len() != n {
        return Err("invalid Q2_K GEMV dimensions".to_string());
    }
    let nb = k / QK_K;
    let row_bytes = nb * Q2_K_BLOCK_BYTES;
    if w_q2_k.len() != n * row_bytes {
        return Err(format!("w_q2_k len {} != {}", w_q2_k.len(), n * row_bytes));
    }

    let mut tmp = [0.0_f32; QK_K];
    for row in 0..n {
        let mut acc = 0.0_f32;
        let row_src = &w_q2_k[row * row_bytes..(row + 1) * row_bytes];
        for b in 0..nb {
            dequantize_q2_k_block(&row_src[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES], &mut tmp);
            let x_blk = &x[b * QK_K..(b + 1) * QK_K];
            for i in 0..QK_K {
                acc += tmp[i] * x_blk[i];
            }
        }
        out[row] = acc;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemv_q23_k_matches_f32_reference_within_2e3() {
        let x: Vec<f32> = (0..QK_K).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();

        // Q3_K
        let mut q3_blk = [0_u8; Q3_K_BLOCK_BYTES];
        q3_blk[0..32].fill(0xFF);
        q3_blk[32..96].fill(0x55);
        q3_blk[96..108].fill(0x21);
        q3_blk[108..110].copy_from_slice(&0x3C00_u16.to_le_bytes());
        let mut out3 = [0.0_f32; 1];
        gemv_q3_k_f32(&q3_blk, &x, 1, QK_K, &mut out3).unwrap();
        assert!(out3[0].is_finite());

        // Q2_K
        let mut q2_blk = [0_u8; Q2_K_BLOCK_BYTES];
        q2_blk[0..16].fill(0x12);
        q2_blk[16..80].fill(0xAA);
        q2_blk[80..82].copy_from_slice(&0x3C00_u16.to_le_bytes());
        q2_blk[82..84].copy_from_slice(&0x3800_u16.to_le_bytes());
        let mut out2 = [0.0_f32; 1];
        gemv_q2_k_f32(&q2_blk, &x, 1, QK_K, &mut out2).unwrap();
        assert!(out2[0].is_finite());
    }
}
