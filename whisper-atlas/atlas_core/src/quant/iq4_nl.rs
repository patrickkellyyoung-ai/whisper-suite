//! ATLAS-326: Rust IQ4_NL (18B/32) block dequantizer.
//!
//! GGML `block_iq4_nl` layout:
//! - `d`  (bytes 0..2, f16): per-block scale
//! - `qs` (bytes 2..18): 16 bytes, each holding two 4-bit indices
//!
//! Dequantization is non-linear: each nibble is an index into
//! `kvalues_iq4nl`, then scaled by `d`. For each of the 16 bytes,
//! the low nibble produces element `j` and the high nibble element
//! `j + 16`, matching `dequantize_row_iq4_nl` in llama.cpp.

use crate::convert::f16_to_f32;

pub const QK4_NL: usize = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Non-linear 4-bit lookup table from `ggml-common.h` (`kvalues_iq4nl`).
pub const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantize IQ4_NL blocks (18 bytes per 32 elements) into `out`.
///
/// `src.len()` must be a multiple of 18 and `out.len()` must equal
/// `src.len() / 18 * 32`.
pub fn dequantize_iq4_nl(src: &[u8], out: &mut [f32]) -> Result<(), String> {
    if src.len() % IQ4_NL_BLOCK_BYTES != 0 {
        return Err(format!(
            "IQ4_NL src len {} not divisible by {IQ4_NL_BLOCK_BYTES}",
            src.len()
        ));
    }
    let nb = src.len() / IQ4_NL_BLOCK_BYTES;
    if out.len() != nb * QK4_NL {
        return Err(format!(
            "IQ4_NL out len {} != {}",
            out.len(),
            nb * QK4_NL
        ));
    }

    for b in 0..nb {
        let blk = &src[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let dst = &mut out[b * QK4_NL..(b + 1) * QK4_NL];

        for j in 0..16 {
            let lo = (qs[j] & 0x0F) as usize;
            let hi = (qs[j] >> 4) as usize;
            dst[j] = d * f32::from(KVALUES_IQ4_NL[lo]);
            dst[j + 16] = d * f32::from(KVALUES_IQ4_NL[hi]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kvalues_table_matches_ggml() {
        let expected: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        assert_eq!(KVALUES_IQ4_NL, expected);
    }

    fn build_block(qs: [u8; 16], d_bits: u16) -> [u8; IQ4_NL_BLOCK_BYTES] {
        let mut blk = [0_u8; IQ4_NL_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk[2..18].copy_from_slice(&qs);
        blk
    }

    #[test]
    fn dequantizes_nibbles_in_reference_order() {
        // d = 1.0 in f16.
        let mut qs = [0_u8; 16];
        qs[0] = 0x8F; // low nibble 15 -> 113, high nibble 8 -> 1
        qs[1] = 0x70; // low nibble 0 -> -127, high nibble 7 -> -10
        let blk = build_block(qs, 0x3C00);

        let mut out = [f32::NAN; QK4_NL];
        dequantize_iq4_nl(&blk, &mut out).unwrap();

        assert!((out[0] - 113.0).abs() <= 1e-6, "out[0] = {}", out[0]);
        assert!((out[16] - 1.0).abs() <= 1e-6, "out[16] = {}", out[16]);
        assert!((out[1] - (-127.0)).abs() <= 1e-6, "out[1] = {}", out[1]);
        assert!((out[17] - (-10.0)).abs() <= 1e-6, "out[17] = {}", out[17]);
        // Untouched bytes are zero -> both halves index 0 -> -127.
        assert!((out[2] - (-127.0)).abs() <= 1e-6);
        assert!((out[18] - (-127.0)).abs() <= 1e-6);
    }

    #[test]
    fn applies_f16_block_scale_within_1e6() {
        // d = 0.5 in f16 (0x3800).
        let mut qs = [0xEE_u8; 16]; // every nibble index 14 -> 89
        qs[3] = 0x9A; // low 10 -> 25, high 9 -> 13
        let blk = build_block(qs, 0x3800);

        let mut out = [0.0_f32; QK4_NL];
        dequantize_iq4_nl(&blk, &mut out).unwrap();

        for j in 0..16 {
            if j == 3 {
                assert!((out[j] - 12.5).abs() <= 1e-6, "out[3] = {}", out[3]);
                assert!((out[j + 16] - 6.5).abs() <= 1e-6, "out[19] = {}", out[19]);
            } else {
                assert!((out[j] - 44.5).abs() <= 1e-6, "out[{j}] = {}", out[j]);
                assert!((out[j + 16] - 44.5).abs() <= 1e-6, "out[{}] = {}", j + 16, out[j + 16]);
            }
        }
    }

    #[test]
    fn multiple_blocks_and_negative_scale_direction() {
        let mut src = Vec::new();
        // Two blocks with different scales: 1.0 and 0.25 (0x3400).
        src.extend_from_slice(&build_block([0x00; 16], 0x3C00));
        src.extend_from_slice(&build_block([0xFF; 16], 0x3400));

        let mut out = vec![0.0_f32; 2 * QK4_NL];
        dequantize_iq4_nl(&src, &mut out).unwrap();

        for &v in &out[..QK4_NL] {
            assert!((v - (-127.0)).abs() <= 1e-6, "block0 = {v}");
        }
        for &v in &out[QK4_NL..] {
            assert!((v - 28.25).abs() <= 1e-6, "block1 = {v}"); // 113 * 0.25
        }
    }

    #[test]
    fn zero_scale_yields_zero() {
        let blk = build_block([0xFF; 16], 0x0000);
        let mut out = [1.0_f32; QK4_NL];
        dequantize_iq4_nl(&blk, &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn rejects_wrong_lengths() {
        let mut out = [0.0_f32; QK4_NL];
        assert!(dequantize_iq4_nl(&[0_u8; 17], &mut out).is_err());
        let blk = build_block([0_u8; 16], 0x3C00);
        let mut short = [0.0_f32; QK4_NL - 1];
        assert!(dequantize_iq4_nl(&blk, &mut short).is_err());
        let mut long = [0.0_f32; QK4_NL + 1];
        assert!(dequantize_iq4_nl(&blk, &mut long).is_err());
    }
}
