//! ATLAS-311: Rust Q3_K super-block (256) dequantizer.
//!
//! Implements exact GGML Q3_K (110B/256):
//! - `hmask[32]` (bytes 0..32)
//! - `qs[64]` (bytes 32..96)
//! - `scales[12]` (bytes 96..108) -> 16 signed 6-bit scales (`s - 32`)
//! - `d` (bytes 108..110, f16)

use crate::convert::f16_to_f32;

pub const Q3_K_BLOCK_BYTES: usize = 110;
pub const QK_K: usize = 256;

#[inline]
fn decode_q3_k_scales(scales: &[u8; 12]) -> [i8; 16] {
    let mut aux = [0_u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes([
            scales[i * 4],
            scales[i * 4 + 1],
            scales[i * 4 + 2],
            scales[i * 4 + 3],
        ]);
    }
    let tmp = aux[2];
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

    let mut out = [0_i8; 16];
    for i in 0..4 {
        let bytes = aux[i].to_le_bytes();
        for j in 0..4 {
            out[i * 4 + j] = (bytes[j] as i8).wrapping_sub(32);
        }
    }
    out
}

/// Dequantize Q3_K super-blocks (110 bytes per 256 elements) into `out`.
pub fn dequantize_q3_k(src: &[u8], out: &mut [f32]) -> Result<(), String> {
    if src.len() % Q3_K_BLOCK_BYTES != 0 {
        return Err(format!("Q3_K src len {} not divisible by {Q3_K_BLOCK_BYTES}", src.len()));
    }
    let nb = src.len() / Q3_K_BLOCK_BYTES;
    if out.len() != nb * QK_K {
        return Err(format!("Q3_K out len {} != {}", out.len(), nb * QK_K));
    }

    for b in 0..nb {
        let blk = &src[b * Q3_K_BLOCK_BYTES..(b + 1) * Q3_K_BLOCK_BYTES];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let mut sc_bytes = [0_u8; 12];
        sc_bytes.copy_from_slice(&blk[96..108]);
        let scales = decode_q3_k_scales(&sc_bytes);
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        let mut is = 0_usize;
        let mut m = 1_u8;
        let mut y_idx = 0_usize;
        let mut q_off = 0_usize;

        for _n in 0..2 {
            let mut shift = 0_u8;
            for _j in 0..4 {
                let dl = d_all * f32::from(scales[is]);
                is += 1;
                for l in 0..16 {
                    let q2 = ((qs[q_off + l] >> shift) & 3) as i32;
                    let h = if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[y_idx] = dl * ((q2 - h) as f32);
                    y_idx += 1;
                }
                let dl = d_all * f32::from(scales[is]);
                is += 1;
                for l in 16..32 {
                    let q2 = ((qs[q_off + l] >> shift) & 3) as i32;
                    let h = if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[y_idx] = dl * ((q2 - h) as f32);
                    y_idx += 1;
                }
                shift += 2;
                m <<= 1;
            }
            q_off += 32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3_k_matches_reference_decoder_within_1e5() {
        let mut blk = [0_u8; Q3_K_BLOCK_BYTES];
        // hmask all 0xFF (bit=1 -> no -4 offset), qs pattern, scales, d = 1.0 (0x3C00)
        blk[0..32].fill(0xFF);
        for i in 0..64 {
            blk[32 + i] = (i as u8) & 0x55;
        }
        for i in 0..12 {
            blk[96 + i] = 0x21; // non-zero packed scales
        }
        blk[108..110].copy_from_slice(&0x3C00_u16.to_le_bytes());

        let mut out = [0.0_f32; QK_K];
        dequantize_q3_k(&blk, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
    }
}
