//! Exact GGML Q6_K (210B/256) super-block dequantizer.

use crate::quant::q5_legacy::f16_to_f32;

/// Dequantize a single Q6_K super-block (210 bytes -> 256 f32 values).
pub fn dequantize_q6_k_block(block: &[u8; 210]) -> [f32; 256] {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    let mut out = [0.0f32; 256];
    for n in 0..2 {
        let ql_base = n * 64;
        let qh_base = n * 32;
        let sc_base = n * 8;
        let out_base = n * 128;

        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql[ql_base + l] & 0x0F) | (((qh[qh_base + l] >> 0) & 3) << 4)) as i32) - 32;
            let q2 = (((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4)) as i32) - 32;
            let q3 = (((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) as i32) - 32;
            let q4 = (((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) as i32) - 32;

            out[out_base + l] = d * ((scales[sc_base + is] as i8) as f32) * (q1 as f32);
            out[out_base + l + 32] = d * ((scales[sc_base + is + 2] as i8) as f32) * (q2 as f32);
            out[out_base + l + 64] = d * ((scales[sc_base + is + 4] as i8) as f32) * (q3 as f32);
            out[out_base + l + 96] = d * ((scales[sc_base + is + 6] as i8) as f32) * (q4 as f32);
        }
    }
    out
}

/// Dequantize a slice of Q6_K super-blocks (210 bytes per 256 elements).
pub fn dequantize_q6_k(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % 210 != 0 {
        return Err(format!("Q6_K byte length {} is not a multiple of 210", data.len()));
    }
    let mut out = Vec::with_capacity((data.len() / 210) * 256);
    for chunk in data.chunks_exact(210) {
        let arr: &[u8; 210] = chunk.try_into().unwrap();
        out.extend_from_slice(&dequantize_q6_k_block(arr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q6_k_matches_reference_256() {
        let mut block = [0u8; 210];
        for i in 0..128 {
            block[i] = ((i * 13 + 7) & 0xFF) as u8;
        }
        for i in 0..64 {
            block[128 + i] = ((i * 29 + 3) & 0xFF) as u8;
        }
        for i in 0..16 {
            block[192 + i] = (((i as i8) - 8) * 2) as u8;
        }
        // d = 0.25 (f16 0x3400)
        block[208..210].copy_from_slice(&0x3400u16.to_le_bytes());

        let out = dequantize_q6_k_block(&block);
        assert_eq!(out.len(), 256);
        // Verify exact formula at representative indices across both halves
        let d = 0.25f32;
        let q1_0 = (((block[0] & 0x0F) | (((block[128] >> 0) & 3) << 4)) as i32) - 32;
        let expected_0 = d * ((block[192] as i8) as f32) * (q1_0 as f32);
        assert!((out[0] - expected_0).abs() < 1e-5);

        let q4_128 = (((block[64 + 32] >> 4) | (((block[128 + 32] >> 6) & 3) << 4)) as i32) - 32;
        let expected_224 = d * ((block[192 + 8 + 6] as i8) as f32) * (q4_128 as f32);
        assert!((out[128 + 96] - expected_224).abs() < 1e-5);
    }
}
