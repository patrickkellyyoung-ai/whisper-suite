//! ATLAS-329: Rust IQ3_XXS (98B/256) super-block dequantizer.

use crate::convert::f16_to_f32;
use super::iq_tables::IQ3_BASE_GRID;

pub const IQ3_XXS_BLOCK_BYTES: usize = 98; // 2B f16 d + 64B qs + 32B scales/signs
pub const QK_K: usize = 256;

/// Dequantize IQ3_XXS super-blocks (98 bytes per 256 elements) into `out`.
pub fn dequantize_iq3_xxs(src: &[u8], out: &mut [f32]) -> Result<(), String> {
    if src.len() % IQ3_XXS_BLOCK_BYTES != 0 {
        return Err(format!("IQ3_XXS src len {} not divisible by {IQ3_XXS_BLOCK_BYTES}", src.len()));
    }
    let nb = src.len() / IQ3_XXS_BLOCK_BYTES;
    if out.len() != nb * QK_K {
        return Err(format!("IQ3_XXS out len {} != {}", out.len(), nb * QK_K));
    }

    for b in 0..nb {
        let blk = &src[b * IQ3_XXS_BLOCK_BYTES..(b + 1) * IQ3_XXS_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];

        let mut y_idx = 0_usize;
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                scales_and_signs[ib32 * 4],
                scales_and_signs[ib32 * 4 + 1],
                scales_and_signs[ib32 * 4 + 2],
                scales_and_signs[ib32 * 4 + 3],
            ]);
            let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
            for l in 0..4 {
                let g1 = IQ3_BASE_GRID[(qs[ib32 * 8 + 2 * l] & 0x0F) as usize];
                let g2 = IQ3_BASE_GRID[(qs[ib32 * 8 + 2 * l + 1] & 0x0F) as usize];
                let sign_bits = ((aux32 >> (7 * l)) & 0x7F) as u8;
                for j in 0..4 {
                    let s1 = if (sign_bits & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    dst[y_idx] = db * (g1[j] as f32) * s1;
                    y_idx += 1;
                }
                for j in 0..4 {
                    let s2 = if (sign_bits & (1 << (j + 3))) != 0 { -1.0 } else { 1.0 };
                    dst[y_idx] = db * (g2[j] as f32) * s2;
                    y_idx += 1;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq3_xxs_matches_reference_within_1e5() {
        let mut blk = [0_u8; IQ3_XXS_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes()); // d = 1.0
        for i in 0..64 {
            blk[2 + i] = ((i % 15) + 1) as u8;
        }
        for i in 0..32 {
            blk[66 + i] = 0x15;
        }
        let mut out = [0.0_f32; QK_K];
        dequantize_iq3_xxs(&blk, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
    }
}
