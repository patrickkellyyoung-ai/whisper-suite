//! Exact Q5_0 (22B/32) and Q5_1 (24B/32) 5-bit high-bit unpacking and f32 dequantization.

/// Convert IEEE 754 binary16 (f16) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits & 0x7C00) >> 10;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        let f_frac = m << 13;
        return f32::from_bits(sign | f_exp | f_frac);
    } else if exp == 0x1F {
        // Inf / NaN
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }

    let f_exp = ((exp as u32) + 112) << 23;
    let f_frac = frac << 13;
    f32::from_bits(sign | f_exp | f_frac)
}

/// Dequantize a single Q5_0 block (22 bytes -> 32 f32 values).
pub fn dequantize_q5_0_block(block: &[u8; 22]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..22];

    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let xh_0 = ((qh >> j) & 1) << 4;
        let xh_1 = ((qh >> (j + 16)) & 1) << 4;
        let x0 = (((qs[j] & 0x0F) as u32) | xh_0) as i32 - 16;
        let x1 = ((((qs[j] >> 4) & 0x0F) as u32) | xh_1) as i32 - 16;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
    out
}

/// Dequantize a single Q5_1 block (24 bytes -> 32 f32 values).
pub fn dequantize_q5_1_block(block: &[u8; 24]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..24];

    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let xh_0 = ((qh >> j) & 1) << 4;
        let xh_1 = ((qh >> (j + 16)) & 1) << 4;
        let x0 = ((qs[j] & 0x0F) as u32) | xh_0;
        let x1 = (((qs[j] >> 4) & 0x0F) as u32) | xh_1;
        out[j] = (x0 as f32) * d + m;
        out[j + 16] = (x1 as f32) * d + m;
    }
    out
}

/// Dequantize a slice of Q5_0 blocks (22 bytes per 32 elements).
pub fn dequantize_q5_0(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % 22 != 0 {
        return Err(format!("Q5_0 byte length {} is not a multiple of 22", data.len()));
    }
    let mut out = Vec::with_capacity((data.len() / 22) * 32);
    for chunk in data.chunks_exact(22) {
        let arr: &[u8; 22] = chunk.try_into().unwrap();
        out.extend_from_slice(&dequantize_q5_0_block(arr));
    }
    Ok(out)
}

/// Dequantize a slice of Q5_1 blocks (24 bytes per 32 elements).
pub fn dequantize_q5_1(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % 24 != 0 {
        return Err(format!("Q5_1 byte length {} is not a multiple of 24", data.len()));
    }
    let mut out = Vec::with_capacity((data.len() / 24) * 32);
    for chunk in data.chunks_exact(24) {
        let arr: &[u8; 24] = chunk.try_into().unwrap();
        out.extend_from_slice(&dequantize_q5_1_block(arr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q5_0_signed_edge_unpacking() {
        // d = 1.0 (f16 0x3C00)
        let mut block = [0u8; 22];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        // qh: set bit 0 = 0 (low=0 -> -16), bit 16 = 1 (high=16+15=31 -> +15)
        let qh: u32 = 1u32 << 16;
        block[2..6].copy_from_slice(&qh.to_le_bytes());
        // qs[0]: low nibble = 0x0, high nibble = 0xF
        block[6] = 0xF0;

        let out = dequantize_q5_0_block(&block);
        assert!((out[0] - (-16.0)).abs() < 1e-6, "Expected -16.0, got {}", out[0]);
        assert!((out[16] - 15.0).abs() < 1e-6, "Expected 15.0, got {}", out[16]);
    }

    #[test]
    fn test_q5_1_unsigned_edge_unpacking() {
        // d = 0.5 (f16 0x3800), m = 2.0 (f16 0x4000)
        let mut block = [0u8; 24];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x4000u16.to_le_bytes());
        // qh: bit 0 = 0 (val=0), bit 16 = 1 (val=31)
        let qh: u32 = 1u32 << 16;
        block[4..8].copy_from_slice(&qh.to_le_bytes());
        block[8] = 0xF0;

        let out = dequantize_q5_1_block(&block);
        assert!((out[0] - 2.0).abs() < 1e-6, "Expected 2.0, got {}", out[0]);
        assert!((out[16] - (31.0 * 0.5 + 2.0)).abs() < 1e-6, "Expected 17.5, got {}", out[16]);
    }
}
