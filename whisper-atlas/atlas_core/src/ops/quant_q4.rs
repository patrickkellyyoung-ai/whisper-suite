//! ATLAS-111: Q4_0 4-bit block-quantized CPU MatMul kernel.
//!
//! Fused `C = A @ W^T` where `A` is FP32 `[m, k]` and `W` is an `[n, k]` matrix
//! stored as GGML **Q4_0** blocks. A block holds 32 weights in 18 bytes:
//!
//! ```text
//! bytes 0..2   f16 scale d (little-endian)
//! bytes 2..18  16 bytes of packed nibbles
//!              weight[j]      = ( (byte[j] & 0x0F) - 8 ) * d     j in 0..16
//!              weight[j + 16] = ( (byte[j] >>  4 ) - 8 ) * d     j in 0..16
//! ```
//!
//! This is the on-disk layout used by real GGUF files: the first 16 weights are
//! the LOW nibbles, the last 16 are the HIGH nibbles, and nibbles are unsigned
//! with an offset of 8 (so the representable values are `-8d ..= 7d`).
//!
//! The kernel dequantizes **on the fly**: it never materialises a dequantized
//! copy of `W`. Per block it forms the integer-weighted sum
//! `sum_j a[j]*(lo_j-8) + a[j+16]*(hi_j-8)` and multiplies by `d` once.
//!
//! # Documented tolerance
//! * Versus the dequantize-then-FP32-matmul reference (same weights): results
//!   differ only by FP32 summation order, `<= 1e-4 * max(1, |ref|)` for the
//!   sizes tested (k up to 512).
//! * Versus the *original unquantized* weights (quantization error): each
//!   weight is off by at most `|d|` (round-to-nearest gives `|d|/2`; the one
//!   clipped extreme can reach `|d|`), so each output is bounded by
//!   `sum_blocks |d_b| * sum_j |a_j|`. [`error_bound`] computes that bound and
//!   the tests assert the measured error is inside it.
//!
//! Every shape problem is an `Err`, never a panic or an out-of-bounds read.

use super::embed::f16_bits_to_f32;

/// Weights per Q4_0 block.
pub const Q4_0_BLOCK: usize = 32;
/// Bytes per Q4_0 block: 2-byte f16 scale + 16 bytes of packed nibbles.
pub const Q4_0_BYTES: usize = 18;

/// Errors returned by the Q4_0 kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q4Error {
    /// Inner dimension is zero or not a multiple of 32.
    InvalidInnerDim { k: usize },
    /// Weight buffer does not hold `n * k / 32` whole blocks.
    TruncatedWeights { needed: usize, actual: usize },
    /// Activation slice length is not `m * k`.
    SliceLengthMismatch { expected: usize, actual: usize },
    /// A dimension product overflowed `usize`.
    SizeOverflow,
}

impl core::fmt::Display for Q4Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Q4Error::InvalidInnerDim { k } => {
                write!(f, "inner dim K={k} must be a non-zero multiple of {Q4_0_BLOCK}")
            }
            Q4Error::TruncatedWeights { needed, actual } => {
                write!(f, "Q4_0 weights truncated: need {needed} bytes, have {actual}")
            }
            Q4Error::SliceLengthMismatch { expected, actual } => {
                write!(f, "activation slice has {actual} elements, expected {expected}")
            }
            Q4Error::SizeOverflow => write!(f, "Q4_0 matmul size overflows usize"),
        }
    }
}

impl std::error::Error for Q4Error {}

pub type Result<T> = core::result::Result<T, Q4Error>;

/// Bytes needed for one `[k]` row of Q4_0 weights, or `None` if `k` is not a
/// non-zero whole number of blocks.
pub fn row_bytes(k: usize) -> Option<usize> {
    if k == 0 || k % Q4_0_BLOCK != 0 {
        return None;
    }
    (k / Q4_0_BLOCK).checked_mul(Q4_0_BYTES)
}

/// Sum of one block's weighted nibbles against 32 activations (scale not applied).
#[inline]
fn block_dot(acts: &[f32], packed: &[u8]) -> f32 {
    debug_assert!(acts.len() == Q4_0_BLOCK && packed.len() == Q4_0_BYTES - 2);
    let mut dot = 0.0f32;
    for (j, &byte) in packed.iter().enumerate() {
        let lo = i32::from(byte & 0x0F) - 8;
        let hi = i32::from(byte >> 4) - 8;
        dot += acts[j] * lo as f32 + acts[j + 16] * hi as f32;
    }
    dot
}

/// Fused `C = A @ W^T` for Q4_0 weights.
///
/// * `a`: row-major FP32 `[m, k]`
/// * `weights`: row-major `[n, k]` Q4_0 blocks (`k / 32` blocks per row)
/// * returns row-major FP32 `[m, n]`
///
/// `m == 0` or `n == 0` yields an empty result; `k` must be a non-zero multiple
/// of 32 because a quantized row cannot be partial.
pub fn matmul_q4_0(a: &[f32], weights: &[u8], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    let row = row_bytes(k).ok_or(Q4Error::InvalidInnerDim { k })?;
    let needed = n.checked_mul(row).ok_or(Q4Error::SizeOverflow)?;
    if weights.len() < needed {
        return Err(Q4Error::TruncatedWeights { needed, actual: weights.len() });
    }
    let expected = m.checked_mul(k).ok_or(Q4Error::SizeOverflow)?;
    if a.len() != expected {
        return Err(Q4Error::SliceLengthMismatch { expected, actual: a.len() });
    }
    let mut out = vec![0.0f32; m.checked_mul(n).ok_or(Q4Error::SizeOverflow)?];
    if m == 0 || n == 0 {
        return Ok(out);
    }
    let weights = &weights[..needed];
    let blocks = k / Q4_0_BLOCK;
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let w_row = &weights[j * row..(j + 1) * row];
            let mut acc = 0.0f32;
            for b in 0..blocks {
                let block = &w_row[b * Q4_0_BYTES..(b + 1) * Q4_0_BYTES];
                let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                acc += scale * block_dot(&a_row[b * Q4_0_BLOCK..(b + 1) * Q4_0_BLOCK], &block[2..]);
            }
            out[i * n + j] = acc;
        }
    }
    Ok(out)
}

/// Dot product of one FP32 activation vector with one Q4_0 weight row.
pub fn dot_q4_0(acts: &[f32], row: &[u8]) -> Result<f32> {
    let k = acts.len();
    let needed = row_bytes(k).ok_or(Q4Error::InvalidInnerDim { k })?;
    if row.len() < needed {
        return Err(Q4Error::TruncatedWeights { needed, actual: row.len() });
    }
    let mut acc = 0.0f32;
    for (b, block) in row[..needed].chunks_exact(Q4_0_BYTES).enumerate() {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        acc += scale * block_dot(&acts[b * Q4_0_BLOCK..(b + 1) * Q4_0_BLOCK], &block[2..]);
    }
    Ok(acc)
}

/// Dequantize `n` rows of length `k` to FP32 (reference / debugging only; the
/// matmul never calls this).
pub fn dequantize_q4_0(weights: &[u8], n: usize, k: usize) -> Result<Vec<f32>> {
    let row = row_bytes(k).ok_or(Q4Error::InvalidInnerDim { k })?;
    let needed = n.checked_mul(row).ok_or(Q4Error::SizeOverflow)?;
    if weights.len() < needed {
        return Err(Q4Error::TruncatedWeights { needed, actual: weights.len() });
    }
    let mut out = Vec::with_capacity(n.checked_mul(k).ok_or(Q4Error::SizeOverflow)?);
    for block in weights[..needed].chunks_exact(Q4_0_BYTES) {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let packed = &block[2..];
        out.extend(packed.iter().map(|&x| (i32::from(x & 0x0F) - 8) as f32 * d));
        out.extend(packed.iter().map(|&x| (i32::from(x >> 4) - 8) as f32 * d));
    }
    Ok(out)
}

/// f32 -> f16 bits, round-to-nearest-even (handles subnormals, overflow to inf, NaN).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let man = x & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x0200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00; // overflow -> inf
    }
    if e <= 0 {
        if e < -10 {
            return sign; // underflow -> signed zero
        }
        let m = man | 0x0080_0000; // implicit leading 1
        let shift = (14 - e) as u32; // 14..=24
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        if rem > mid || (rem == mid && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1; // may carry into the exponent, which is correct
    }
    sign | half as u16
}

/// Quantize one row (`len % 32 == 0`) to Q4_0 the way GGML's reference does:
/// `d = max_signed / -8` where `max_signed` is the element with the largest
/// magnitude (sign kept); `q = clamp(trunc(x/d + 8.5), 0, 15)`.
pub fn quantize_row_q4_0(row: &[f32]) -> Result<Vec<u8>> {
    let k = row.len();
    let bytes = row_bytes(k).ok_or(Q4Error::InvalidInnerDim { k })?;
    let mut out = Vec::with_capacity(bytes);
    for block in row.chunks_exact(Q4_0_BLOCK) {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &x in block {
            if x.abs() > amax {
                amax = x.abs();
                max = x;
            }
        }
        let d = max / -8.0;
        let d_bits = f32_to_f16_bits(d);
        // Use the scale as it will be *stored* so encode/decode agree.
        let d_stored = f16_bits_to_f32(d_bits);
        let id = if d_stored != 0.0 { 1.0 / d_stored } else { 0.0 };
        out.extend_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            let q = |x: f32| ((x * id + 8.5) as i32).clamp(0, 15) as u8;
            out.push(q(block[j]) | (q(block[j + 16]) << 4));
        }
    }
    Ok(out)
}

/// Worst-case absolute error of `matmul_q4_0` output `[i, j]` versus the
/// original unquantized weights: `sum_blocks |d_b| * sum_j |a_j|`.
pub fn error_bound(acts_row: &[f32], quantized_row: &[u8]) -> Result<f32> {
    let k = acts_row.len();
    let needed = row_bytes(k).ok_or(Q4Error::InvalidInnerDim { k })?;
    if quantized_row.len() < needed {
        return Err(Q4Error::TruncatedWeights { needed, actual: quantized_row.len() });
    }
    let mut bound = 0.0f32;
    for (b, block) in quantized_row[..needed].chunks_exact(Q4_0_BYTES).enumerate() {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]])).abs();
        let asum: f32 = acts_row[b * Q4_0_BLOCK..(b + 1) * Q4_0_BLOCK].iter().map(|x| x.abs()).sum();
        bound += d * asum;
    }
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul::matmul_bt;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn rand_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len).map(|_| lcg(&mut s) * scale).collect()
    }

    /// Build one raw block from a scale (exactly representable half) + 32 signed values -8..=7.
    fn raw_block(scale_bits: u16, vals: &[i32; 32]) -> Vec<u8> {
        let mut out = scale_bits.to_le_bytes().to_vec();
        for j in 0..16 {
            let lo = (vals[j] + 8) as u8;
            let hi = (vals[j + 16] + 8) as u8;
            assert!(lo < 16 && hi < 16);
            out.push(lo | (hi << 4));
        }
        out
    }

    #[test]
    fn layout_low_nibbles_are_first_sixteen_weights() {
        // d = 1.0 (0x3C00). weight[0] = -8 (nibble 0), weight[16] = 7 (nibble 15).
        let mut vals = [0i32; 32];
        vals[0] = -8;
        vals[16] = 7;
        vals[1] = 3;
        vals[17] = -5;
        let w = raw_block(0x3C00, &vals);
        assert_eq!(w.len(), Q4_0_BYTES);
        assert_eq!(w[2], 0x0 | (15 << 4)); // byte 0: lo=0 (-8), hi=15 (+7)
        let deq = dequantize_q4_0(&w, 1, 32).unwrap();
        for j in 0..32 {
            assert_eq!(deq[j], vals[j] as f32, "weight {j}");
        }
    }

    #[test]
    fn single_block_matches_hand_arithmetic() {
        // scale 0.5 (0x3800); vals[0]=6, vals[1]=-4, vals[17]=2 ; acts = 1,2,..., at those slots
        let mut vals = [0i32; 32];
        vals[0] = 6;
        vals[1] = -4;
        vals[17] = 2;
        let w = raw_block(0x3800, &vals);
        let mut acts = vec![0.0f32; 32];
        acts[0] = 1.0;
        acts[1] = 2.0;
        acts[17] = 3.0;
        // (1*6 + 2*-4 + 3*2) = 4 ; * 0.5 = 2.0  (exact in f32)
        assert_eq!(matmul_q4_0(&acts, &w, 1, 32, 1).unwrap(), vec![2.0]);
        assert_eq!(dot_q4_0(&acts, &w).unwrap(), 2.0);
    }

    #[test]
    fn extremes_and_negative_scale() {
        let mut vals = [0i32; 32];
        vals[0] = -8;
        vals[16] = 7;
        let w = raw_block(0xC000, &vals); // scale -2.0
        let mut acts = vec![0.0f32; 32];
        acts[0] = 1.0;
        acts[16] = 1.0;
        // -2 * (-8 + 7) = 2
        assert_eq!(matmul_q4_0(&acts, &w, 1, 32, 1).unwrap(), vec![2.0]);
    }

    #[test]
    fn all_nibble_values_decode_exactly() {
        // Every one of the 16 nibble codes appears in both halves.
        let mut vals = [0i32; 32];
        for j in 0..16 {
            vals[j] = j as i32 - 8;
            vals[j + 16] = 7 - j as i32;
        }
        let w = raw_block(0x3C00, &vals);
        let deq = dequantize_q4_0(&w, 1, 32).unwrap();
        for j in 0..32 {
            assert_eq!(deq[j], vals[j] as f32);
        }
        // matmul with one-hot activations extracts each weight.
        for j in 0..32 {
            let mut a = vec![0.0f32; 32];
            a[j] = 1.0;
            assert_eq!(matmul_q4_0(&a, &w, 1, 32, 1).unwrap()[0], vals[j] as f32, "one-hot {j}");
        }
    }

    #[test]
    fn matches_dequantized_reference_within_tolerance() {
        for &(m, k, n) in &[(1usize, 32usize, 1usize), (3, 64, 5), (4, 96, 7), (2, 512, 9), (8, 256, 16)] {
            let w_f32 = rand_vec(n * k, 11 + k as u64, 1.5);
            let mut q = Vec::new();
            for r in 0..n {
                q.extend(quantize_row_q4_0(&w_f32[r * k..(r + 1) * k]).unwrap());
            }
            let a = rand_vec(m * k, 99 + n as u64, 1.0);
            let got = matmul_q4_0(&a, &q, m, k, n).unwrap();
            let deq = dequantize_q4_0(&q, n, k).unwrap();
            let want = matmul_bt(&a, &deq, m, k, n).unwrap();
            assert_eq!(got.len(), m * n);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let tol = 1e-4 * w.abs().max(1.0);
                assert!((g - w).abs() <= tol, "m{m} k{k} n{n} [{i}]: got {g}, want {w}");
            }
        }
    }

    #[test]
    fn quantization_error_versus_original_weights_is_inside_bound() {
        let (m, k, n) = (4usize, 256usize, 8usize);
        let w_f32 = rand_vec(n * k, 7, 2.0);
        let a = rand_vec(m * k, 8, 1.0);
        let mut q = Vec::new();
        for r in 0..n {
            q.extend(quantize_row_q4_0(&w_f32[r * k..(r + 1) * k]).unwrap());
        }
        let got = matmul_q4_0(&a, &q, m, k, n).unwrap();
        let exact = matmul_bt(&a, &w_f32, m, k, n).unwrap();
        let rb = row_bytes(k).unwrap();
        let mut worst_ratio = 0.0f32;
        for i in 0..m {
            for j in 0..n {
                let bound = error_bound(&a[i * k..(i + 1) * k], &q[j * rb..(j + 1) * rb]).unwrap();
                let err = (got[i * n + j] - exact[i * n + j]).abs();
                assert!(err <= bound * 1.0001 + 1e-4, "[{i},{j}] err {err} > bound {bound}");
                worst_ratio = worst_ratio.max(err / bound);
            }
        }
        // It really is lossy-but-useful: errors are well under the worst case.
        assert!(worst_ratio < 0.5, "typical error should be far below worst-case, got {worst_ratio}");
        // ... and not secretly lossless: some error exists.
        assert!(got.iter().zip(&exact).any(|(g, e)| (g - e).abs() > 1e-6));
    }

    #[test]
    fn quantizer_roundtrip_error_is_at_most_one_scale_per_weight() {
        let row = rand_vec(256, 21, 3.0);
        let q = quantize_row_q4_0(&row).unwrap();
        let deq = dequantize_q4_0(&q, 1, 256).unwrap();
        for (b, chunk) in q.chunks_exact(Q4_0_BYTES).enumerate() {
            let d = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])).abs();
            for j in 0..32 {
                let idx = b * 32 + j;
                assert!((row[idx] - deq[idx]).abs() <= d * 1.001, "weight {idx}");
            }
        }
    }

    #[test]
    fn f32_to_f16_roundtrips_every_half() {
        for h in 0u32..=0xFFFF {
            let h = h as u16;
            let f = f16_bits_to_f32(h);
            if f.is_nan() {
                assert!(f16_bits_to_f32(f32_to_f16_bits(f)).is_nan());
            } else {
                assert_eq!(f32_to_f16_bits(f), h, "half {h:#06x} ({f})");
            }
        }
        assert_eq!(f32_to_f16_bits(70000.0), 0x7C00); // overflow -> inf
        assert_eq!(f32_to_f16_bits(1e-9), 0x0000); // underflow -> 0
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
    }

    #[test]
    fn all_zero_block_quantizes_and_multiplies_to_zero() {
        let q = quantize_row_q4_0(&[0.0f32; 32]).unwrap();
        assert_eq!(matmul_q4_0(&[1.0f32; 32], &q, 1, 32, 1).unwrap(), vec![0.0]);
    }

    #[test]
    fn rejects_bad_shapes_without_panicking() {
        let w = vec![0u8; Q4_0_BYTES];
        assert_eq!(matmul_q4_0(&[0.0; 31], &w, 1, 31, 1), Err(Q4Error::InvalidInnerDim { k: 31 }));
        assert_eq!(matmul_q4_0(&[], &w, 1, 0, 1), Err(Q4Error::InvalidInnerDim { k: 0 }));
        assert_eq!(
            matmul_q4_0(&[0.0; 32], &w[..17], 1, 32, 1),
            Err(Q4Error::TruncatedWeights { needed: 18, actual: 17 })
        );
        assert_eq!(
            matmul_q4_0(&[0.0; 31], &w, 1, 32, 1),
            Err(Q4Error::SliceLengthMismatch { expected: 32, actual: 31 })
        );
        assert_eq!(matmul_q4_0(&[0.0; 32], &w, 1, 32, usize::MAX), Err(Q4Error::SizeOverflow));
        assert_eq!(matmul_q4_0(&[], &w, usize::MAX, 32, 1), Err(Q4Error::SizeOverflow));
        assert!(dot_q4_0(&[0.0; 33], &w).is_err());
        assert!(quantize_row_q4_0(&[0.0; 33]).is_err());
    }

    #[test]
    fn empty_m_or_n_gives_empty_output() {
        let w = vec![0u8; Q4_0_BYTES];
        assert_eq!(matmul_q4_0(&[], &w, 0, 32, 1).unwrap(), Vec::<f32>::new());
        assert_eq!(matmul_q4_0(&[0.0; 32], &[], 1, 32, 0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn trailing_extra_weight_bytes_are_ignored() {
        let mut vals = [0i32; 32];
        vals[0] = 1;
        let mut w = raw_block(0x3C00, &vals);
        w.extend_from_slice(&[0xFF; 40]);
        let mut a = vec![0.0f32; 32];
        a[0] = 5.0;
        assert_eq!(matmul_q4_0(&a, &w, 1, 32, 1).unwrap(), vec![5.0]);
    }
}
