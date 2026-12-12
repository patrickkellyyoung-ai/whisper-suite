//! ATLAS-306: Rust Q4_0 (18B/32) and Q4_1 (20B/32) block dequantizer.
//!
//! Zero-heap-copy dequantization directly into caller-provided `&mut [f32]` slices.

use crate::convert::f16_to_f32;

pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q4_1_BLOCK_BYTES: usize = 20;
pub const QK4_0: usize = 32;
pub const QK4_1: usize = 32;

/// Dequantize Q4_0 blocks (18 bytes per 32 elements: 2B f16 `d` + 16B packed nibbles)
/// into `out` with zero heap allocations.
pub fn dequantize_q4_0(src: &[u8], out: &mut [f32]) -> Result<(), String> {
    if src.len() % Q4_0_BLOCK_BYTES != 0 {
        return Err(format!("Q4_0 src len {} not divisible by {Q4_0_BLOCK_BYTES}", src.len()));
    }
    let nb = src.len() / Q4_0_BLOCK_BYTES;
    if out.len() != nb * QK4_0 {
        return Err(format!("Q4_0 out len {} != {}", out.len(), nb * QK4_0));
    }

    for b in 0..nb {
        let blk = &src[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * QK4_0..(b + 1) * QK4_0];
        for j in 0..16 {
            let byte = blk[2 + j];
            let q0 = ((byte & 0x0F) as i32) - 8;
            let q1 = ((byte >> 4) as i32) - 8;
            dst[j] = (q0 as f32) * d;
            dst[j + 16] = (q1 as f32) * d;
        }
    }
    Ok(())
}

/// Dequantize Q4_1 blocks (20 bytes per 32 elements: 2B f16 `d` + 2B f16 `m` + 16B packed nibbles)
/// into `out` with zero heap allocations.
pub fn dequantize_q4_1(src: &[u8], out: &mut [f32]) -> Result<(), String> {
    if src.len() % Q4_1_BLOCK_BYTES != 0 {
        return Err(format!("Q4_1 src len {} not divisible by {Q4_1_BLOCK_BYTES}", src.len()));
    }
    let nb = src.len() / Q4_1_BLOCK_BYTES;
    if out.len() != nb * QK4_1 {
        return Err(format!("Q4_1 out len {} != {}", out.len(), nb * QK4_1));
    }

    for b in 0..nb {
        let blk = &src[b * Q4_1_BLOCK_BYTES..(b + 1) * Q4_1_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let dst = &mut out[b * QK4_1..(b + 1) * QK4_1];
        for j in 0..16 {
            let byte = blk[4 + j];
            let q0 = (byte & 0x0F) as f32;
            let q1 = (byte >> 4) as f32;
            dst[j] = q0 * d + m;
            dst[j + 16] = q1 * d + m;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_and_q4_1_match_reference_within_1e5() {
        // Q4_0: d = 0.5 (f16 0x3800)
        let mut q4_0_src = [0_u8; 18];
        q4_0_src[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        for j in 0..16 {
            q4_0_src[2 + j] = ((j as u8) & 0x0F) | (((15 - j as u8) & 0x0F) << 4);
        }
        let mut out0 = [0.0_f32; 32];
        dequantize_q4_0(&q4_0_src, &mut out0).unwrap();
        for j in 0..16 {
            let exp0 = ((j as i32 - 8) as f32) * 0.5;
            let exp1 = (((15 - j as i32) - 8) as f32) * 0.5;
            assert!((out0[j] - exp0).abs() < 1e-5);
            assert!((out0[j + 16] - exp1).abs() < 1e-5);
        }

        // Q4_1: d = 0.5 (0x3800), m = -2.0 (0xC000)
        let mut q4_1_src = [0_u8; 20];
        q4_1_src[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        q4_1_src[2..4].copy_from_slice(&0xC000_u16.to_le_bytes());
        for j in 0..16 {
            q4_1_src[4 + j] = ((j as u8) & 0x0F) | (((15 - j as u8) & 0x0F) << 4);
        }
        let mut out1 = [0.0_f32; 32];
        dequantize_q4_1(&q4_1_src, &mut out1).unwrap();
        for j in 0..16 {
            let exp0 = (j as f32) * 0.5 - 2.0;
            let exp1 = ((15 - j) as f32) * 0.5 - 2.0;
            assert!((out1[j] - exp0).abs() < 1e-5);
            assert!((out1[j + 16] - exp1).abs() < 1e-5);
        }
    }
}
