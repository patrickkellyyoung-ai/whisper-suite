//! ATLAS-327: Rust IQ4_XS (136B/256) super-block dequantizer.
//!
//! GGML `block_iq4_xs` layout:
//! - `d`  (bytes 0..2, f16): per-block scale
//! - `dmin` (bytes 2..4, f16): per-block min
//! - `scales` (bytes 4..16, 12 bytes): 6-bit sub-scales and 4-bit mins for
//!   the 8 sub-blocks (each 32 weights)
//! - `qs` (bytes 16..144): 128 bytes, each holding two 4-bit indices
//!
//! Dequantization is linear: each nibble is a signed 4-bit value in
//! [-8, 7], scaled by the sub-block scale, minus the sub-block min.

use crate::convert::f16_to_f32;

pub const IQ4_XS_BLOCK_SIZE: usize = 256;
pub const IQ4_XS_BYTES_PER_BLOCK: usize = 144;

/// Unpack 6-bit scale and 4-bit min for sub-block `j` (0..8) from the 12-byte
/// `scales` array, mirroring GGML's `get_scale_min_iq4xs`.
#[inline]
pub fn get_scale_min_iq4xs(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 15)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Dequantize a single 144-byte IQ4_XS super-block into 256 `f32` values.
pub fn dequantize_iq4_xs_block(block: &[u8; IQ4_XS_BYTES_PER_BLOCK], out: &mut [f32; IQ4_XS_BLOCK_SIZE]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales: &[u8; 12] = block[4..16].try_into().unwrap();
    let qs = &block[16..144];

    let mut is = 0usize;
    let mut out_idx = 0usize;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1) = get_scale_min_iq4xs(is, scales);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);

        let (sc2, m2) = get_scale_min_iq4xs(is + 1, scales);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);

        for &qb in q {
            out[out_idx] = d1 * ((qb & 0x0F) as i32 as f32) - min1;
            out_idx += 1;
        }
        for &qb in q {
            out[out_idx] = d2 * ((qb >> 4) as i32 as f32) - min2;
            out_idx += 1;
        }
        is += 2;
    }
}

/// Dequantize a slice of IQ4_XS super-blocks into `f32` values.
pub fn dequantize_iq4_xs(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % IQ4_XS_BYTES_PER_BLOCK != 0 {
        return Err(format!(
            "IQ4_XS byte length {} is not a multiple of {}",
            data.len(),
            IQ4_XS_BYTES_PER_BLOCK
        ));
    }
    let num_blocks = data.len() / IQ4_XS_BYTES_PER_BLOCK;
    let mut out = vec![0.0f32; num_blocks * IQ4_XS_BLOCK_SIZE];
    for (b_idx, chunk) in data.chunks_exact(IQ4_XS_BYTES_PER_BLOCK).enumerate() {
        let block: &[u8; IQ4_XS_BYTES_PER_BLOCK] = chunk.try_into().unwrap();
        let dst: &mut [f32; IQ4_XS_BLOCK_SIZE] = (&mut out
            [b_idx * IQ4_XS_BLOCK_SIZE..(b_idx + 1) * IQ4_XS_BLOCK_SIZE])
            .try_into()
            .unwrap();
        dequantize_iq4_xs_block(block, dst);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::cublas::f32_to_f16;

    #[test]
    fn iq4_xs_dequantizes_superblock_within_1e5() {
        let mut block = [0u8; IQ4_XS_BYTES_PER_BLOCK];
        let d_bits = f32_to_f16(0.5);
        let dmin_bits = f32_to_f16(0.25);
        block[0..2].copy_from_slice(&d_bits.to_le_bytes());
        block[2..4].copy_from_slice(&dmin_bits.to_le_bytes());

        // Sub-block 0: scale=2, min=1; sub-block 1: scale=4, min=2
        block[4] = 2;
        block[8] = 1;
        block[5] = 4;
        block[9] = 2;

        // First 32 bytes of qs: low nibble = 3, high nibble = 5 -> byte 0x53
        for b in &mut block[16..48] {
            *b = 0x53;
        }

        let out = dequantize_iq4_xs(&block).unwrap();
        assert_eq!(out.len(), 256);

        // Sub-block 0 (indices 0..32): 0.5 * 2 * 3 - 0.25 * 1 = 2.75
        for &v in &out[0..32] {
            assert!((v - 2.75).abs() < 1e-5, "got {v}");
        }
        // Sub-block 1 (indices 32..64): 0.5 * 4 * 5 - 0.25 * 2 = 9.5
        for &v in &out[32..64] {
            assert!((v - 9.5).abs() < 1e-5, "got {v}");
        }
    }

    #[test]
    fn rejects_wrong_lengths() {
        assert!(dequantize_iq4_xs(&[0u8; 143]).is_err());
        assert!(dequantize_iq4_xs(&[0u8; 145]).is_err());
    }
}
