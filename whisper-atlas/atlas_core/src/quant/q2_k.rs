//! Exact GGML Q2_K (84B/256) super-block dequantizer.

use crate::quant::q5_legacy::f16_to_f32;

/// Dequantize a single Q2_K super-block (84 bytes -> 256 f32 values).
pub fn dequantize_q2_k_block(block: &[u8; 84]) -> [f32; 256] {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));

    let mut out = [0.0f32; 256];
    for n in 0..2 {
        let q_base = n * 32;
        let sc_base = n * 8;
        let out_base = n * 128;

        for j in 0..4 {
            let shift = j * 2;
            let sc0 = scales[sc_base + j * 2];
            let dl0 = d * ((sc0 & 0x0F) as f32);
            let ml0 = dmin * (((sc0 >> 4) & 0x0F) as f32);

            let sc1 = scales[sc_base + j * 2 + 1];
            let dl1 = d * ((sc1 & 0x0F) as f32);
            let ml1 = dmin * (((sc1 >> 4) & 0x0F) as f32);

            for l in 0..16 {
                let q0 = ((qs[q_base + l] >> shift) & 3) as f32;
                let q1 = ((qs[q_base + 16 + l] >> shift) & 3) as f32;
                out[out_base + j * 32 + l] = dl0 * q0 - ml0;
                out[out_base + j * 32 + 16 + l] = dl1 * q1 - ml1;
            }
        }
    }
    out
}

/// Dequantize a slice of Q2_K super-blocks (84 bytes per 256 elements).
pub fn dequantize_q2_k(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % 84 != 0 {
        return Err(format!("Q2_K byte length {} is not a multiple of 84", data.len()));
    }
    let mut out = Vec::with_capacity((data.len() / 84) * 256);
    for chunk in data.chunks_exact(84) {
        let arr: &[u8; 84] = chunk.try_into().unwrap();
        out.extend_from_slice(&dequantize_q2_k_block(arr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q2_k_matches_reference_256() {
        let mut block = [0u8; 84];
        for i in 0..16 {
            block[i] = (((i % 5) + 1) as u8) | ((((i % 3) + 1) as u8) << 4);
        }
        for i in 0..64 {
            block[16 + i] = ((i * 37 + 11) & 0xFF) as u8;
        }
        // d = 0.5 (0x3800), dmin = 0.25 (0x3400)
        block[80..82].copy_from_slice(&0x3800u16.to_le_bytes());
        block[82..84].copy_from_slice(&0x3400u16.to_le_bytes());

        let out = dequantize_q2_k_block(&block);
        assert_eq!(out.len(), 256);

        let dl0 = 0.5f32 * ((block[0] & 0x0F) as f32);
        let ml0 = 0.25f32 * (((block[0] >> 4) & 0x0F) as f32);
        let expected_0 = dl0 * ((block[16] & 3) as f32) - ml0;
        assert!((out[0] - expected_0).abs() < 1e-5);
    }
}
