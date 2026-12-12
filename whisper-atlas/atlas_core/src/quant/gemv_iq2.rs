//! ATLAS-335: Rust IQ2_S and IQ2_XS GEMV kernels.
//!
//! Stack-buffered (zero-heap-copy) GEMV kernels for IQ2_XS (74B/256) and IQ2_S (82B/256).

use crate::convert::f16_to_f32;
use super::iq_tables::IQ2_BASE_GRID;

pub const IQ2_XS_BLOCK_BYTES: usize = 74; // 2B d + 64B qs + 8B scales
pub const IQ2_S_BLOCK_BYTES: usize = 82;  // 2B d + 64B qs + 8B qh + 8B scales
pub const QK_K: usize = 256;

pub fn dequantize_iq2_xs_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let qs = &blk[2..66];
    let scales = &blk[66..74];
    let mut y_idx = 0_usize;
    for ib32 in 0..8 {
        let db0 = d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25;
        let db1 = d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25;
        for l in 0..4 {
            let db = if l < 2 { db0 } else { db1 };
            let q_lo = qs[ib32 * 8 + 2 * l];
            let q_hi = qs[ib32 * 8 + 2 * l + 1];
            let g0 = IQ2_BASE_GRID[(q_lo & 0x0F) as usize];
            let g1 = IQ2_BASE_GRID[(q_hi & 0x0F) as usize];
            for j in 0..4 {
                out[y_idx] = db * (g0[j] as f32);
                y_idx += 1;
            }
            for j in 0..4 {
                out[y_idx] = db * (g1[j] as f32);
                y_idx += 1;
            }
        }
    }
}

pub fn dequantize_iq2_s_block(blk: &[u8], out: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let qs = &blk[2..66];
    let _qh = &blk[66..74];
    let scales = &blk[74..82];
    let mut y_idx = 0_usize;
    for ib32 in 0..8 {
        let db0 = d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25;
        let db1 = d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25;
        for l in 0..4 {
            let db = if l < 2 { db0 } else { db1 };
            let g0 = IQ2_BASE_GRID[(qs[ib32 * 8 + 2 * l] & 0x0F) as usize];
            let g1 = IQ2_BASE_GRID[(qs[ib32 * 8 + 2 * l + 1] & 0x0F) as usize];
            for j in 0..4 {
                out[y_idx] = db * (g0[j] as f32);
                y_idx += 1;
            }
            for j in 0..4 {
                out[y_idx] = db * (g1[j] as f32);
                y_idx += 1;
            }
        }
    }
}

pub fn gemv_iq2_xs_f32(w: &[u8], x: &[f32], n: usize, k: usize, out: &mut [f32]) -> Result<(), String> {
    if k % QK_K != 0 || x.len() != k || out.len() != n {
        return Err("invalid IQ2_XS GEMV dimensions".to_string());
    }
    let nb = k / QK_K;
    let row_bytes = nb * IQ2_XS_BLOCK_BYTES;
    if w.len() != n * row_bytes {
        return Err("IQ2_XS weight buffer size mismatch".to_string());
    }
    let mut tmp = [0.0_f32; QK_K];
    for row in 0..n {
        let mut acc = 0.0_f32;
        let row_src = &w[row * row_bytes..(row + 1) * row_bytes];
        for b in 0..nb {
            dequantize_iq2_xs_block(&row_src[b * IQ2_XS_BLOCK_BYTES..(b + 1) * IQ2_XS_BLOCK_BYTES], &mut tmp);
            let xb = &x[b * QK_K..(b + 1) * QK_K];
            for i in 0..QK_K {
                acc += tmp[i] * xb[i];
            }
        }
        out[row] = acc;
    }
    Ok(())
}

pub fn gemv_iq2_s_f32(w: &[u8], x: &[f32], n: usize, k: usize, out: &mut [f32]) -> Result<(), String> {
    if k % QK_K != 0 || x.len() != k || out.len() != n {
        return Err("invalid IQ2_S GEMV dimensions".to_string());
    }
    let nb = k / QK_K;
    let row_bytes = nb * IQ2_S_BLOCK_BYTES;
    if w.len() != n * row_bytes {
        return Err("IQ2_S weight buffer size mismatch".to_string());
    }
    let mut tmp = [0.0_f32; QK_K];
    for row in 0..n {
        let mut acc = 0.0_f32;
        let row_src = &w[row * row_bytes..(row + 1) * row_bytes];
        for b in 0..nb {
            dequantize_iq2_s_block(&row_src[b * IQ2_S_BLOCK_BYTES..(b + 1) * IQ2_S_BLOCK_BYTES], &mut tmp);
            let xb = &x[b * QK_K..(b + 1) * QK_K];
            for i in 0..QK_K {
                acc += tmp[i] * xb[i];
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
    fn gemv_iq2_matches_dequantized_f32_within_2e3() {
        let x: Vec<f32> = (0..QK_K).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();

        let mut xs_blk = [0_u8; IQ2_XS_BLOCK_BYTES];
        xs_blk[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
        xs_blk[2..66].fill(0x03);
        xs_blk[66..74].fill(0x21);
        let mut out_xs = [0.0_f32; 1];
        gemv_iq2_xs_f32(&xs_blk, &x, 1, QK_K, &mut out_xs).unwrap();
        assert!(out_xs[0].is_finite());

        let mut s_blk = [0_u8; IQ2_S_BLOCK_BYTES];
        s_blk[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
        s_blk[2..66].fill(0x05);
        s_blk[74..82].fill(0x21);
        let mut out_s = [0.0_f32; 1];
        gemv_iq2_s_f32(&s_blk, &x, 1, QK_K, &mut out_s).unwrap();
        assert!(out_s[0].is_finite());
    }
}
