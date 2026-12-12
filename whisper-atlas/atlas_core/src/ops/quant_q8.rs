//! ATLAS-110: Q8_0 / I8 quantized CPU MatMul kernel.
//!
//! Fused `C = A @ W^T` where `A` is FP32 `[m, k]` and `W` is an `[n, k]`
//! matrix stored as GGML Q8_0 blocks: 32 `i8` weights plus one `f16` scale
//! per block (34 bytes, scale first, little-endian).
//!
//! The kernel never materialises a dequantized copy of `W`. For each output
//! element it walks the k axis block by block, takes the integer dot product
//! of the 32 weights with the 32 activations, and applies that block's scale
//! once:
//!
//! ```text
//! y[m, n] = sum_blocks  d_block * sum_j  a[m, block*32 + j] * q[block, j]
//! ```
//!
//! Arithmetic is FP32; the integer dot product is exact for the 32 terms
//! (they fit an `i32` well below 2^31 for any realistic activation range,
//! and the accumulation is done in `f32` after conversion). This is the same
//! arithmetic as dequantize-then-FP32-matmul, only regrouped, so results
//! differ at most by float rounding.
//!
//! Like the other kernels, every shape problem is an `Err`, never a panic or
//! an out-of-bounds read: `k` must be a non-zero multiple of 32, the weight
//! buffer must hold `n * k / 32` whole blocks, and slice lengths are checked
//! with overflow-safe arithmetic.

use super::embed::f16_bits_to_f32;

/// Values per Q8_0 block.
pub const Q8_0_BLOCK: usize = 32;
/// Bytes per Q8_0 block: 2-byte f16 scale followed by 32 signed bytes.
pub const Q8_0_BYTES: usize = 34;

/// Errors returned by the Q8_0 kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q8Error {
    /// Inner dimension is zero or not a multiple of 32.
    InvalidInnerDim { k: usize },
    /// Weight buffer does not hold `n * k / 32` whole blocks.
    TruncatedWeights { needed: usize, actual: usize },
    /// Activation slice length is not `m * k`.
    SliceLengthMismatch { expected: usize, actual: usize },
    /// A dimension product overflowed `usize`.
    SizeOverflow,
}

impl core::fmt::Display for Q8Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Q8Error::InvalidInnerDim { k } => write!(
                f,
                "inner dim K={k} must be a non-zero multiple of {Q8_0_BLOCK}"
            ),
            Q8Error::TruncatedWeights { needed, actual } => {
                write!(f, "Q8_0 weights truncated: need {needed} bytes, have {actual}")
            }
            Q8Error::SliceLengthMismatch { expected, actual } => {
                write!(f, "activation slice has {actual} elements, expected {expected}")
            }
            Q8Error::SizeOverflow => write!(f, "Q8_0 matmul size overflows usize"),
        }
    }
}

impl std::error::Error for Q8Error {}

pub type Result<T> = core::result::Result<T, Q8Error>;

/// Bytes needed for one `[k]` row of Q8_0 weights, or `None` if `k` is not a
/// whole number of blocks.
pub fn row_bytes(k: usize) -> Option<usize> {
    if k == 0 || k % Q8_0_BLOCK != 0 {
        return None;
    }
    (k / Q8_0_BLOCK).checked_mul(Q8_0_BYTES)
}

/// Fused `C = A @ W^T` for Q8_0 weights.
///
/// * `a`: row-major FP32 `[m, k]`
/// * `weights`: row-major `[n, k]` Q8_0 blocks (`k / 32` blocks per row)
/// * returns row-major FP32 `[m, n]`
///
/// `m == 0` or `n == 0` yields an empty result; `k` must be a non-zero
/// multiple of 32 because a quantized row cannot be partial.
pub fn matmul_q8_0(a: &[f32], weights: &[u8], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    let row = row_bytes(k).ok_or(Q8Error::InvalidInnerDim { k })?;
    let needed = n.checked_mul(row).ok_or(Q8Error::SizeOverflow)?;
    if weights.len() < needed {
        return Err(Q8Error::TruncatedWeights { needed, actual: weights.len() });
    }
    let expected = m.checked_mul(k).ok_or(Q8Error::SizeOverflow)?;
    if a.len() != expected {
        return Err(Q8Error::SliceLengthMismatch { expected, actual: a.len() });
    }

    let blocks = k / Q8_0_BLOCK;
    let mut out = vec![0.0f32; m.checked_mul(n).ok_or(Q8Error::SizeOverflow)?];
    if m == 0 || n == 0 {
        return Ok(out);
    }
    let weights = &weights[..needed];

    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let w_row = &weights[j * row..(j + 1) * row];
            let mut acc = 0.0f32;
            for b in 0..blocks {
                let block = &w_row[b * Q8_0_BYTES..(b + 1) * Q8_0_BYTES];
                let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let acts = &a_row[b * Q8_0_BLOCK..(b + 1) * Q8_0_BLOCK];
                let mut dot = 0.0f32;
                for (idx, &raw) in block[2..].iter().enumerate() {
                    dot += acts[idx] * f32::from(raw as i8);
                }
                acc += scale * dot;
            }
            out[i * n + j] = acc;
        }
    }
    Ok(out)
}

/// Dot product of one FP32 activation vector with one Q8_0 weight row.
///
/// `row` must be whole blocks (`k % 32 == 0`, `row.len() == k / 32 * 34`) and
/// `acts.len()` must equal `k`.
pub fn dot_q8_0(acts: &[f32], row: &[u8]) -> Result<f32> {
    let k = acts.len();
    let needed = row_bytes(k).ok_or(Q8Error::InvalidInnerDim { k })?;
    if row.len() < needed {
        return Err(Q8Error::TruncatedWeights { needed, actual: row.len() });
    }
    let mut acc = 0.0f32;
    for (b, block) in row[..needed].chunks_exact(Q8_0_BYTES).enumerate() {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let acts = &acts[b * Q8_0_BLOCK..(b + 1) * Q8_0_BLOCK];
        let mut dot = 0.0f32;
        for (idx, &raw) in block[2..].iter().enumerate() {
            dot += acts[idx] * f32::from(raw as i8);
        }
        acc += scale * dot;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::dispatch::{dequantize_weights, WeightDtype};
    use crate::ops::matmul::matmul_bt;

    fn f16_bits(v: f32) -> u16 {
        // Test values are exactly representable halves (0.5, 1.0, 2.0, -1.0).
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..30).contains(&exp), "value {v} not a normal half");
        let mant = ((bits >> 13) & 0x3ff) as u16;
        sign | ((exp as u16) << 10) | mant
    }

    fn block(scale: f32, vals: &[i8; 32]) -> Vec<u8> {
        let mut out = f16_bits(scale).to_le_bytes().to_vec();
        out.extend(vals.iter().map(|v| *v as u8));
        out
    }

    fn lcg_weights(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(rows * (k / Q8_0_BLOCK) * Q8_0_BYTES);
        for _ in 0..rows * (k / Q8_0_BLOCK) {
            let scale = 0.25 + (state % 4) as f32 * 0.25; // 0.25 .. 1.0
            let mut vals = [0i8; 32];
            for v in vals.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = ((state >> 33) % 255) as i32 as i8; // -128..126
            }
            out.extend(block(scale, &vals));
        }
        out
    }

    fn lcg_acts(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 1e-4 * w.abs().max(1.0);
            assert!((g - w).abs() <= tol, "{what}[{i}]: got {g}, want {w}");
        }
    }

    #[test]
    fn single_block_matches_hand_arithmetic() {
        // A = [1, 2, 3, 4, 0...], W block = scale 0.5, q = [8, -4, 2, 0...]
        let mut acts = vec![0.0f32; 32];
        acts[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        let mut vals = [0i8; 32];
        vals[0] = 8;
        vals[1] = -4;
        vals[2] = 2;
        let w = block(0.5, &vals);
        // dot = 1*8 + 2*(-4) + 3*2 = 8 - 8 + 6 = 6; scaled by 0.5 -> 3.0
        let got = matmul_q8_0(&acts, &w, 1, 32, 1).unwrap();
        assert_eq!(got, vec![3.0]);
        assert_eq!(dot_q8_0(&acts, &w).unwrap(), 3.0);
    }

    #[test]
    fn negative_scales_and_values_are_handled() {
        let mut vals = [0i8; 32];
        vals[0] = -128;
        vals[1] = 127;
        let w = block(-2.0, &vals);
        let mut acts = vec![0.0f32; 32];
        acts[0] = 1.0;
        acts[1] = 1.0;
        // (-2) * (-128 + 127) = (-2) * (-1) = 2
        assert_eq!(matmul_q8_0(&acts, &w, 1, 32, 1).unwrap(), vec![2.0]);
    }

    #[test]
    fn multi_block_rows_apply_each_block_scale() {
        let mut vals_a = [0i8; 32];
        vals_a[0] = 4;
        let mut vals_b = [0i8; 32];
        vals_b[0] = 2;
        let mut w = block(0.5, &vals_a);
        w.extend(block(3.0, &vals_b)); // two blocks, k = 64
        let mut acts = vec![0.0f32; 64];
        acts[0] = 1.0; // block 0
        acts[32] = 1.0; // block 1
        // 0.5*4 + 3.0*2 = 8.0
        assert_eq!(matmul_q8_0(&acts, &w, 1, 64, 1).unwrap(), vec![8.0]);
    }

    #[test]
    fn matches_dequantize_then_fp32_matmul_on_random_data() {
        let (m, k, n) = (3usize, 64usize, 5usize);
        let a = lcg_acts(m * k, 7);
        let w = lcg_weights(n, k, 11);
        let fused = matmul_q8_0(&a, &w, m, k, n).unwrap();
        let dequant = dequantize_weights(&w, n, k, WeightDtype::Q8_0).unwrap();
        let reference = matmul_bt(&a, &dequant, m, k, n).unwrap();
        close(&fused, &reference, "fused vs dequantized reference");
    }

    #[test]
    fn each_row_uses_its_own_weight_blocks() {
        let mut vals = [0i8; 32];
        vals[0] = 10;
        let mut w = block(1.0, &vals);
        w.extend(block(2.0, &vals));
        let acts = vec![1.0f32; 32];
        let mut other = vec![0.0f32; 32];
        other[1] = 1.0; // weight index 1 is zero in both rows -> dot is 0
        // n=2, m=2: A rows differ, W rows differ.
        let a = [acts, other].concat();
        let got = matmul_q8_0(&a, &w, 2, 32, 2).unwrap();
        assert_eq!(got, vec![10.0, 20.0, 0.0, 0.0]);
    }

    #[test]
    fn empty_m_or_n_is_an_empty_result() {
        let w = lcg_weights(1, 32, 3);
        assert_eq!(matmul_q8_0(&[], &w, 0, 32, 1).unwrap(), Vec::<f32>::new());
        assert_eq!(matmul_q8_0(&[1.0; 32], &[], 1, 32, 0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn inner_dim_must_be_whole_blocks() {
        for k in [0usize, 1, 31, 33, 63] {
            assert_eq!(
                matmul_q8_0(&vec![1.0; k.max(1)], &[0u8; 128], 1, k, 1),
                Err(Q8Error::InvalidInnerDim { k }),
                "k={k}"
            );
            assert_eq!(row_bytes(k), None, "k={k}");
        }
        assert_eq!(row_bytes(32), Some(34));
        assert_eq!(row_bytes(64), Some(68));
    }

    #[test]
    fn truncated_weights_are_reported_not_read() {
        let w = lcg_weights(2, 64, 5);
        let short = &w[..w.len() - 1];
        assert_eq!(
            matmul_q8_0(&[1.0; 64], short, 1, 64, 2),
            Err(Q8Error::TruncatedWeights { needed: 136, actual: 135 })
        );
        assert_eq!(
            dot_q8_0(&[1.0; 32], &w[..33]),
            Err(Q8Error::TruncatedWeights { needed: 34, actual: 33 })
        );
    }

    #[test]
    fn activation_length_mismatch_is_reported() {
        let w = lcg_weights(1, 32, 9);
        assert_eq!(
            matmul_q8_0(&[1.0; 31], &w, 1, 32, 1),
            Err(Q8Error::SliceLengthMismatch { expected: 32, actual: 31 })
        );
    }

    #[test]
    fn oversized_dimensions_do_not_wrap() {
        // n * row_bytes overflows usize on 64-bit only for absurd n; check the
        // guarded path with usize::MAX rather than allocating.
        assert!(matches!(
            matmul_q8_0(&[1.0; 32], &[0u8; 34], 1, 32, usize::MAX),
            Err(Q8Error::SizeOverflow)
        ));
    }

    #[test]
    fn dot_matches_matmul_single_row() {
        let k = 96;
        let w = lcg_weights(3, k, 21);
        let acts = lcg_acts(k, 22);
        let row = 1;
        let expected = matmul_q8_0(&acts, &w, 1, k, 3).unwrap()[row];
        let got = dot_q8_0(&acts, &w[row * row_bytes(k).unwrap()..]).unwrap();
        assert!((got - expected).abs() <= 1e-4 * expected.abs().max(1.0), "{got} vs {expected}");
    }
}
