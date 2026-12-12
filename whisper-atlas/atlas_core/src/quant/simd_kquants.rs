//! Runtime-dispatched AVX2 dots for Q4_K and Q6_K rows, with a scalar fallback.
//!
//! Each super-block is expanded with the existing dequantizers. The inner
//! product then runs eight-wide AVX2 multiply-adds when the CPU has AVX2,
//! otherwise the portable scalar loop.

use crate::quant::q4_k::{dequantize_q4_k_block, Q4_K_BLOCK_SIZE, Q4_K_BYTES_PER_BLOCK};
use crate::quant::q6_k::dequantize_q6_k_block;

const Q6_K_BYTES: usize = 210;

pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
        i += 8;
    }
    let mut lane = [0.0f32; 8];
    _mm256_storeu_ps(lane.as_mut_ptr(), acc);
    let mut sum = dot_f32_scalar(&lane, &[1.0; 8]);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

pub fn avx2_selected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return std::is_x86_feature_detected!("avx2");
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn dot_blocks(weights: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(weights.len(), x.len());
    dot_f32(weights, x)
}

/// Dot one or more Q4_K rows (144 bytes per 256 values) with an f32 vector.
pub fn dot_q4_k(weights: &[u8], x: &[f32]) -> Result<f32, String> {
    if weights.len() % Q4_K_BYTES_PER_BLOCK != 0 {
        return Err("Q4_K byte length is not a multiple of 144".into());
    }
    let blocks = weights.len() / Q4_K_BYTES_PER_BLOCK;
    if x.len() != blocks * Q4_K_BLOCK_SIZE {
        return Err(format!(
            "x length {} does not match {} Q4_K values",
            x.len(),
            blocks * Q4_K_BLOCK_SIZE
        ));
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let raw: &[u8; Q4_K_BYTES_PER_BLOCK] = weights
            [b * Q4_K_BYTES_PER_BLOCK..(b + 1) * Q4_K_BYTES_PER_BLOCK]
            .try_into()
            .unwrap();
        let mut decoded = [0.0f32; Q4_K_BLOCK_SIZE];
        dequantize_q4_k_block(raw, &mut decoded);
        let start = b * Q4_K_BLOCK_SIZE;
        sum += dot_blocks(&decoded, &x[start..start + Q4_K_BLOCK_SIZE]);
    }
    Ok(sum)
}

/// Dot one or more Q6_K rows (210 bytes per 256 values) with an f32 vector.
pub fn dot_q6_k(weights: &[u8], x: &[f32]) -> Result<f32, String> {
    if weights.len() % Q6_K_BYTES != 0 {
        return Err("Q6_K byte length is not a multiple of 210".into());
    }
    let blocks = weights.len() / Q6_K_BYTES;
    if x.len() != blocks * 256 {
        return Err(format!(
            "x length {} does not match {} Q6_K values",
            x.len(),
            blocks * 256
        ));
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let raw: &[u8; Q6_K_BYTES] = weights[b * Q6_K_BYTES..(b + 1) * Q6_K_BYTES]
            .try_into()
            .unwrap();
        let decoded = dequantize_q6_k_block(raw);
        let start = b * 256;
        sum += dot_blocks(&decoded, &x[start..start + 256]);
    }
    Ok(sum)
}

fn scalar_dot_decoded(decoded: &[f32], x: &[f32]) -> f32 {
    dot_f32_scalar(decoded, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q4_block() -> [u8; Q4_K_BYTES_PER_BLOCK] {
        let mut block = [0u8; Q4_K_BYTES_PER_BLOCK];
        block[0] = 0x00;
        block[1] = 0x3c; // f16 1.0
        for s in 4..8 {
            block[s] = 1;
        }
        for q in 16..144 {
            block[q] = 0x34;
        }
        block
    }

    fn q6_block() -> [u8; Q6_K_BYTES] {
        let mut block = [0u8; Q6_K_BYTES];
        block[192] = 1;
        block[208] = 0x00;
        block[209] = 0x3c;
        block[0] = 0x11;
        block
    }

    #[test]
    fn q4_and_q6_avx2_match_scalar_fallback() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 0.4).collect();
        let q4 = q4_block();
        let q6 = q6_block();
        let mut decoded = [0.0f32; 256];
        dequantize_q4_k_block(&q4, &mut decoded);
        let scalar_q4 = scalar_dot_decoded(&decoded, &x);
        let fast_q4 = dot_q4_k(&q4, &x).unwrap();
        assert!((fast_q4 - scalar_q4).abs() < 1.0e-3, "{fast_q4} vs {scalar_q4}");

        let decoded6 = dequantize_q6_k_block(&q6);
        let scalar_q6 = scalar_dot_decoded(&decoded6, &x);
        let fast_q6 = dot_q6_k(&q6, &x).unwrap();
        assert!((fast_q6 - scalar_q6).abs() < 1.0e-3, "{fast_q6} vs {scalar_q6}");
        assert!(fast_q4 != 0.0 && fast_q6 != 0.0);
        if avx2_selected() {
            let direct = unsafe { dot_f32_avx2(&decoded, &x) };
            assert!((direct - scalar_q4).abs() < 1.0e-3);
        }
    }

    #[test]
    fn rejects_bad_lengths() {
        assert!(dot_q4_k(&[0u8; 10], &[0.0; 256]).is_err());
        assert!(dot_q6_k(&[0u8; 210], &[0.0; 10]).is_err());
    }
}
