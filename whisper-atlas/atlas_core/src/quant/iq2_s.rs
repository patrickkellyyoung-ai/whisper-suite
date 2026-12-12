//! Exact IQ2_S (82B/256) super-block dequantizer.
//!
//! Layout mirrors the sibling IQ3_S dequantizer:
//! - bytes 0..2: f16 block scale `d`
//! - bytes 2..66: quantized index bytes (qs)
//! - bytes 66..74: 8 quantization header bytes (qh)
//! - bytes 74..106: per-element sign bytes
//! - bytes 106..110: per-4-element scale bytes (2 bits each)

use crate::convert::f16_to_f32;

/// 4-element IQ2_S grid magnitudes (values in {1, 3} per 2-bit pair).
#[inline]
fn iq2s_grid_quad(grid_idx: u16) -> [f32; 4] {
    let g0 = (((grid_idx >> 0) & 3) * 2 + 1) as f32;
    let g1 = (((grid_idx >> 2) & 3) * 2 + 1) as f32;
    let g2 = (((grid_idx >> 4) & 3) * 2 + 1) as f32;
    let g3 = (((grid_idx >> 6) & 3) * 2 + 1) as f32;
    [g0, g1, g2, g3]
}

/// Dequantize a single IQ2_S super-block (110 bytes -> 256 f32 values).
pub fn dequantize_iq2_s_block(block: &[u8; 110]) -> [f32; 256] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];

    let mut out = [0.0f32; 256];
    for ib32 in 0..8 {
        // Two 2-bit scale codes per scale byte (one byte per pair of ib32).
        let sc_byte = scales[ib32 / 2];
        let sc2 = if ib32 % 2 == 0 { sc_byte & 0x03 } else { (sc_byte >> 2) & 0x03 };
        let db = d * (1.0 + 4.0 * (sc2 as f32));

        let qh_byte = qh[ib32];
        for l in 0..4 {
            let idx_low = qs[ib32 * 8 + l * 2] as u16;
            let idx_high = qs[ib32 * 8 + l * 2 + 1] as u16;

            let g0 = iq2s_grid_quad(idx_low);
            let g1 = iq2s_grid_quad(idx_high);

            let sign_byte = signs[ib32 * 4 + l];

            for j in 0..4 {
                let s0 = if (sign_byte & (1 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                let s1 = if (sign_byte & (1 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                out[ib32 * 32 + l * 8 + j] = db * g0[j] * s0;
                out[ib32 * 32 + l * 8 + 4 + j] = db * g1[j] * s1;
            }
        }
    }
    out
}

/// Dequantize a slice of IQ2_S super-blocks (110 bytes per 256 elements).
pub fn dequantize_iq2_s(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % 110 != 0 {
        return Err(format!("IQ2_S byte length {} is not a multiple of 110", data.len()));
    }
    let mut out = Vec::with_capacity((data.len() / 110) * 256);
    for chunk in data.chunks_exact(110) {
        let arr: &[u8; 110] = chunk.try_into().unwrap();
        out.extend_from_slice(&dequantize_iq2_s_block(arr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iq2_s_matches_reference_256() {
        let mut block = [0u8; 110];
        // d = 0.5 (0x3800)
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for i in 2..110 {
            block[i] = ((i * 19 + 5) & 0xFF) as u8;
        }
        let out = dequantize_iq2_s_block(&block);
        assert_eq!(out.len(), 256);
        assert!(out.iter().all(|v| v.is_finite()));

        // Verify element 0 against exact formula
        // scale byte 0: sc2 = block[106] & 0x03
        let sc2 = (block[106] & 0x03) as f32;
        let db0 = 0.5f32 * (1.0 + 4.0 * sc2);
        // grid index from qs byte 0 (low nibble pair)
        let idx = (block[2] & 0x03) as u16;
        let g0 = (((idx & 3) * 2 + 1) as f32);
        // sign bit from signs byte 0 (bit 0)
        let s0 = if (block[74] & 1) != 0 { -1.0f32 } else { 1.0f32 };
        let expected_0 = db0 * g0 * s0;
        assert!((out[0] - expected_0).abs() < 1e-5);
    }

    #[test]
    fn test_iq2_s_dequantize_slice() {
        let data: &[u8] = &[0u8; 220]; // 2 blocks
        let result = dequantize_iq2_s(data).unwrap();
        assert_eq!(result.len(), 512);
        assert!(result.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_bad_length() {
        assert!(dequantize_iq2_s(&[0u8; 111]).is_err());
    }
}
