//! ATLAS-336: Rust AVX2 SIMD acceleration for IQ4_XS / IQ4_NL dot products.
//!
//! Uses AVX2 `pshufb` (`_mm256_shuffle_epi8`) for 16-entry `KVALUES_IQ4NL` lookup
//! with runtime `is_x86_feature_detected!("avx2")` dispatch and scalar fallback.

use crate::convert::f16_to_f32;
use super::gemv_iq4_nl::{vec_dot_iq4_nl_q8_0, IQ4_NL_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_IQ4_NL};
use super::iq_tables::KVALUES_IQ4NL;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_iq4_nl_q8_0_avx2_block(wb: &[u8], xb: &[u8]) -> i32 {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_lo = _mm256_set1_epi8(0x0F);

    let q128 = _mm_loadu_si128(wb[2..18].as_ptr() as *const __m128i);
    let q_lo = _mm_and_si128(q128, _mm_set1_epi8(0x0F));
    let q_hi = _mm_and_si128(_mm_srli_epi16(q128, 4), _mm_set1_epi8(0x0F));
    let q_idx = _mm256_set_m128i(q_hi, q_lo);
    let q_idx_masked = _mm256_and_si256(q_idx, mask_lo);

    // 32-byte parallel LUT lookup via pshufb
    let w_i8 = _mm256_shuffle_epi8(lut256, q_idx_masked);
    let x_i8 = _mm256_loadu_si256(xb[2..34].as_ptr() as *const __m256i);

    // Sign-extend to i16 in two 128-bit halves and multiply-add to i32
    let w_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w_i8));
    let x_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x_i8));
    let w_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w_i8, 1));
    let x_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x_i8, 1));

    let prod_lo = _mm256_madd_epi16(w_lo, x_lo);
    let prod_hi = _mm256_madd_epi16(w_hi, x_hi);
    let sum256 = _mm256_add_epi32(prod_lo, prod_hi);

    let hi128 = _mm256_extracti128_si256(sum256, 1);
    let lo128 = _mm256_castsi256_si128(sum256);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let shuf = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum64, 0b00_00_00_01);
    let total = _mm_add_epi32(sum64, shuf2);
    _mm_cvtsi128_si32(total)
}

/// AVX2-accelerated `IQ4_NL x Q8_0` dot product with scalar fallback.
pub fn vec_dot_iq4_nl_q8_0_simd(w_iq4_nl: &[u8], x_q8_0: &[u8], k: usize) -> Result<f32, String> {
    if k % QK_IQ4_NL != 0 {
        return Err(format!("k={k} must be a multiple of {QK_IQ4_NL}"));
    }
    let nb = k / QK_IQ4_NL;
    if w_iq4_nl.len() != nb * IQ4_NL_BLOCK_BYTES || x_q8_0.len() != nb * Q8_0_BLOCK_BYTES {
        return Err("buffer size mismatch".to_string());
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let mut sumf = 0.0_f32;
            for b in 0..nb {
                let wb = &w_iq4_nl[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
                let xb = &x_q8_0[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                let d_w = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
                let d_x = f16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));
                let isum = unsafe { dot_iq4_nl_q8_0_avx2_block(wb, xb) };
                sumf += d_w * d_x * (isum as f32);
            }
            return Ok(sumf);
        }
    }

    vec_dot_iq4_nl_q8_0(w_iq4_nl, x_q8_0, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_iq4_nl_bit_exact_parity_with_scalar() {
        let nb = 4;
        let k = nb * QK_IQ4_NL;
        let mut w = vec![0_u8; nb * IQ4_NL_BLOCK_BYTES];
        let mut x = vec![0_u8; nb * Q8_0_BLOCK_BYTES];

        for b in 0..nb {
            w[b * IQ4_NL_BLOCK_BYTES..b * IQ4_NL_BLOCK_BYTES + 2]
                .copy_from_slice(&0x3800_u16.to_le_bytes());
            for j in 0..16 {
                w[b * IQ4_NL_BLOCK_BYTES + 2 + j] =
                    (((j + b) as u8) & 0x0F) | ((((15 - j + b) as u8) & 0x0F) << 4);
            }
            x[b * Q8_0_BLOCK_BYTES..b * Q8_0_BLOCK_BYTES + 2]
                .copy_from_slice(&0x3400_u16.to_le_bytes());
            for j in 0..32 {
                x[b * Q8_0_BLOCK_BYTES + 2 + j] = (((j + b) % 13) as i8 - 6) as u8;
            }
        }

        let scalar = vec_dot_iq4_nl_q8_0(&w, &x, k).unwrap();
        let simd = vec_dot_iq4_nl_q8_0_simd(&w, &x, k).unwrap();
        assert_eq!(scalar.to_bits(), simd.to_bits(), "expected bit-exact parity: {scalar} vs {simd}");
    }
}
