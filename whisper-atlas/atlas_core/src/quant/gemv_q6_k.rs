//! Direct quantized GEMV for GGML **Q6_K** weights (ATLAS-316).
//!
//! `y[r] = sum_k W[r, k] * x[k]` where each weight row is stored as
//! `k / 256` Q6_K blocks and `x` is f32. The weights are **never dequantized
//! into a buffer**: per block the kernel accumulates `sum(q * x)` for each of
//! the 16 sub-blocks of 16 weights, scales each partial sum once by its signed
//! int8 scale, and applies the block's f16 `d` once. Q6_K is what llama.cpp
//! uses for `token_embd.weight` / `output.weight` in many GGUF files, which
//! makes this the logits-projection hot path.
//!
//! ```text
//! struct block_q6_K {            // 210 bytes, 256 weights
//!     uint8_t ql[128];           // low 4 bits
//!     uint8_t qh[64];            // high 2 bits
//!     int8_t  scales[16];        // one signed scale per 16 weights
//!     f16     d;                 // super-block scale
//! };
//! // weight i (0..256), h = i / 128, j = (i % 128) / 32, l = i % 32:
//! //   lo4 = (j & 1 == 0) ? ql[64h + 32*(j/2)... see `decode_index`
//! //   value = d * scales[i / 16] * (q6 - 32),  q6 in 0..=63
//! ```
//!
//! Layout detail (per 128-weight half `h`, lane `l` in 0..32):
//! `q(l)    = ql[64h+l]    & 0xF | (qh[32h+l] >> 0 & 3) << 4`
//! `q(l+32) = ql[64h+l+32] & 0xF | (qh[32h+l] >> 2 & 3) << 4`
//! `q(l+64) = ql[64h+l]    >> 4  | (qh[32h+l] >> 4 & 3) << 4`
//! `q(l+96) = ql[64h+l+32] >> 4  | (qh[32h+l] >> 6 & 3) << 4`.
//!
//! Every shape problem is an `Err`; no input can panic or read out of bounds.

use crate::ops::embed::f16_bits_to_f32;

/// Weights per block (`QK_K`).
pub const QK_K: usize = 256;
/// Bytes per Q6_K block.
pub const BLOCK_BYTES: usize = 210;

const QL: usize = 0;
const QH: usize = 128;
const SC: usize = 192;
const D: usize = 208;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GemvError {
    /// Inner dimension is zero or not a multiple of 256.
    InvalidInnerDim { k: usize },
    /// Weight buffer does not hold `rows * k / 256` whole blocks.
    TruncatedWeights { needed: usize, actual: usize },
    /// Activation vector length is not `k`.
    ActivationLenMismatch { expected: usize, actual: usize },
    /// Output slice length is not `rows`.
    OutputLenMismatch { expected: usize, actual: usize },
    /// A size product overflowed `usize`.
    SizeOverflow,
}

impl core::fmt::Display for GemvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInnerDim { k } => write!(f, "inner dim K={k} must be a non-zero multiple of {QK_K}"),
            Self::TruncatedWeights { needed, actual } => {
                write!(f, "Q6_K weights truncated: need {needed} bytes, have {actual}")
            }
            Self::ActivationLenMismatch { expected, actual } => {
                write!(f, "activation vector has {actual} elements, expected {expected}")
            }
            Self::OutputLenMismatch { expected, actual } => {
                write!(f, "output has {actual} slots, expected {expected}")
            }
            Self::SizeOverflow => write!(f, "Q6_K GEMV size overflows usize"),
        }
    }
}

impl std::error::Error for GemvError {}

/// Bytes of one weight row of `k` elements, or `None` if `k` is not a non-zero
/// multiple of 256 (or the size overflows).
pub fn row_bytes(k: usize) -> Option<usize> {
    if k == 0 || k % QK_K != 0 {
        return None;
    }
    (k / QK_K).checked_mul(BLOCK_BYTES)
}

/// Dot product of one 210-byte block with 256 activations (scale + `d` applied).
#[inline]
fn block_dot(block: &[u8], x: &[f32]) -> f32 {
    debug_assert!(block.len() == BLOCK_BYTES && x.len() == QK_K);
    let d = f16_bits_to_f32(u16::from_le_bytes([block[D], block[D + 1]]));
    let ql = &block[QL..QL + 128];
    let qh = &block[QH..QH + 64];
    let sc = &block[SC..SC + 16];
    let mut sums = [0f32; 16];
    for h in 0..2 {
        let (ql, qh, x) = (&ql[64 * h..64 * h + 64], &qh[32 * h..32 * h + 32], &x[128 * h..128 * h + 128]);
        for l in 0..32 {
            let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
            let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            let is = 8 * h + l / 16;
            sums[is] += q1 as f32 * x[l];
            sums[is + 2] += q2 as f32 * x[l + 32];
            sums[is + 4] += q3 as f32 * x[l + 64];
            sums[is + 6] += q4 as f32 * x[l + 96];
        }
    }
    let mut acc = 0f32;
    for s in 0..16 {
        acc += f32::from(sc[s] as i8) * sums[s];
    }
    d * acc
}

/// Check every size relation BEFORE anything is allocated; returns the row stride.
fn validate(weights_len: usize, rows: usize, k: usize, x_len: usize) -> Result<usize, GemvError> {
    let rb = row_bytes(k).ok_or(GemvError::InvalidInnerDim { k })?;
    if x_len != k {
        return Err(GemvError::ActivationLenMismatch { expected: k, actual: x_len });
    }
    let needed = rows.checked_mul(rb).ok_or(GemvError::SizeOverflow)?;
    if weights_len < needed {
        return Err(GemvError::TruncatedWeights { needed, actual: weights_len });
    }
    Ok(rb)
}

/// `out[r] = dot(W[r, :], x)` for `rows` Q6_K rows of length `k`.
pub fn gemv_into(weights: &[u8], rows: usize, k: usize, x: &[f32], out: &mut [f32]) -> Result<(), GemvError> {
    let rb = validate(weights.len(), rows, k, x.len())?;
    if out.len() != rows {
        return Err(GemvError::OutputLenMismatch { expected: rows, actual: out.len() });
    }
    for (r, o) in out.iter_mut().enumerate() {
        let row = &weights[r * rb..(r + 1) * rb];
        let mut acc = 0f32;
        for (b, block) in row.chunks_exact(BLOCK_BYTES).enumerate() {
            acc += block_dot(block, &x[b * QK_K..(b + 1) * QK_K]);
        }
        *o = acc;
    }
    Ok(())
}

/// Allocating form of [`gemv_into`].
pub fn gemv(weights: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, GemvError> {
    validate(weights.len(), rows, k, x.len())?; // never allocate `rows` floats for an impossible request
    let mut out = vec![0f32; rows];
    gemv_into(weights, rows, k, x, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::quant_q4::f32_to_f16_bits;
    use crate::quant::dtypes;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn f(&mut self) -> f32 {
            (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
        }
    }

    /// Independent encoder: raw 6-bit values (0..64), signed scales, d -> block.
    fn encode(d: f32, sc: &[i8; 16], q: &[u8; QK_K]) -> Vec<u8> {
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for h in 0..2 {
            for l in 0..32 {
                let (q1, q2, q3, q4) = (q[128 * h + l], q[128 * h + 32 + l], q[128 * h + 64 + l], q[128 * h + 96 + l]);
                assert!(q1 < 64 && q2 < 64 && q3 < 64 && q4 < 64);
                ql[64 * h + l] = (q1 & 15) | ((q3 & 15) << 4);
                ql[64 * h + 32 + l] = (q2 & 15) | ((q4 & 15) << 4);
                qh[32 * h + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
        let mut b = Vec::with_capacity(BLOCK_BYTES);
        b.extend_from_slice(&ql);
        b.extend_from_slice(&qh);
        b.extend(sc.iter().map(|s| *s as u8));
        b.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        assert_eq!(b.len(), BLOCK_BYTES);
        b
    }

    /// Literal transliteration of llama.cpp `dequantize_row_q6_K` for one block.
    fn reference_dequant(block: &[u8]) -> Vec<f32> {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let mut ql = &block[0..128];
        let mut qh = &block[128..192];
        let mut sc = &block[192..208];
        let mut y = vec![0f32; QK_K];
        let mut off = 0;
        for _n in (0..QK_K).step_by(128) {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
                y[off + l] = d * f32::from(sc[is] as i8) * q1 as f32;
                y[off + l + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
                y[off + l + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
                y[off + l + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
            }
            off += 128;
            ql = &ql[64..];
            qh = &qh[32..];
            sc = &sc[8..];
        }
        y
    }

    /// Reference GEMV = dequantize every row, f32 matmul in f64.
    fn reference_gemv(w: &[u8], rows: usize, k: usize, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let rb = row_bytes(k).unwrap();
        let (mut val, mut l1) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let mut v = 0f64;
            let mut m = 0f64;
            for (b, blk) in w[r * rb..(r + 1) * rb].chunks_exact(BLOCK_BYTES).enumerate() {
                for (i, wv) in reference_dequant(blk).iter().enumerate() {
                    let t = f64::from(*wv) * f64::from(x[b * QK_K + i]);
                    v += t;
                    m += t.abs();
                }
            }
            val.push(v);
            l1.push(m);
        }
        (val, l1)
    }

    fn random_block(rng: &mut Lcg) -> Vec<u8> {
        let mut b = vec![0u8; BLOCK_BYTES];
        for x in b.iter_mut() {
            *x = rng.next() as u8;
        }
        b[209] &= 0x3F; // finite, modest f16 d
        b
    }

    #[test]
    fn stride_matches_dtype_table() {
        let t = dtypes::by_name("Q6_K").unwrap();
        assert_eq!((t.block_size as usize, t.type_size as usize), (QK_K, BLOCK_BYTES));
        assert_eq!(128 + 64 + 16 + 2, BLOCK_BYTES);
        assert_eq!(row_bytes(512), Some(420));
    }

    #[test]
    fn hand_arithmetic_known_values() {
        let x = vec![1.0f32; QK_K];
        // q=33 -> +1 everywhere, scale 1, d 1 => 256
        assert_eq!(gemv(&encode(1.0, &[1; 16], &[33; QK_K]), 1, QK_K, &x).unwrap(), vec![256.0]);
        // q=32 -> 0
        assert_eq!(gemv(&encode(1.0, &[5; 16], &[32; QK_K]), 1, QK_K, &x).unwrap(), vec![0.0]);
        // q=0 -> -32, scale 2, d 0.5 => 256 * (-32*2*0.5) = -8192
        assert_eq!(gemv(&encode(0.5, &[2; 16], &[0; QK_K]), 1, QK_K, &x).unwrap(), vec![-8192.0]);
        // q=63 -> +31, scale -3, d 1 => 256*31*-3 = -23808
        assert_eq!(gemv(&encode(1.0, &[-3; 16], &[63; QK_K]), 1, QK_K, &x).unwrap(), vec![-23808.0]);
        // per-sub-block scales 1..16 with q=33, x=1 : 16 * sum(1..=16) = 2176
        let mut sc = [0i8; 16];
        for (i, s) in sc.iter_mut().enumerate() {
            *s = i as i8 + 1;
        }
        assert_eq!(gemv(&encode(1.0, &sc, &[33; QK_K]), 1, QK_K, &x).unwrap(), vec![2176.0]);
    }

    #[test]
    fn matches_dequantized_f32_matmul_within_1e3_relative() {
        let mut rng = Lcg(42);
        for &(rows, nblocks) in &[(1usize, 1usize), (3, 1), (7, 2), (16, 3), (5, 5)] {
            let k = nblocks * QK_K;
            let mut w = Vec::new();
            for _ in 0..rows * nblocks {
                w.extend(random_block(&mut rng));
            }
            let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
            let got = gemv(&w, rows, k, &x).unwrap();
            let (want, l1) = reference_gemv(&w, rows, k, &x);
            for r in 0..rows {
                let g = f64::from(got[r]);
                let err = (g - want[r]).abs();
                // 1e-3 relative, measured against the result (or the L1 mass when the sum cancels)
                assert!(err <= 1e-3 * want[r].abs().max(1e-3 * l1[r]).max(1e-9), "rows {rows} k {k} r{r}: {g} vs {}", want[r]);
                assert!(err <= 1e-5 * l1[r].max(1e-9), "tight L1 bound r{r}: err {err} l1 {}", l1[r]);
            }
        }
    }

    #[test]
    fn one_hot_activation_extracts_each_weight_exactly() {
        // Proves the direct (non-dequantizing) bit mapping for all 256 positions.
        let mut rng = Lcg(7);
        let mut q = [0u8; QK_K];
        for v in q.iter_mut() {
            *v = (rng.next() % 64) as u8;
        }
        let mut sc = [0i8; 16];
        for s in sc.iter_mut() {
            *s = (rng.next() % 255) as u8 as i8;
        }
        let d = 0.0625f32;
        let block = encode(d, &sc, &q);
        for p in 0..QK_K {
            let mut x = vec![0f32; QK_K];
            x[p] = 1.0;
            let got = gemv(&block, 1, QK_K, &x).unwrap()[0];
            let want = d * f32::from(sc[p / 16]) * (i32::from(q[p]) - 32) as f32;
            assert!((got - want).abs() <= 1e-6 * want.abs().max(1.0), "p {p}: {got} vs {want}");
            if want == 0.0 {
                assert_eq!(got, 0.0, "p {p}: zero weight must contribute exactly zero");
            }
        }
    }

    #[test]
    fn rows_are_independent_and_ordered() {
        let mut rng = Lcg(3);
        let (rows, k) = (6usize, 2 * QK_K);
        let mut w = Vec::new();
        for _ in 0..rows * 2 {
            w.extend(random_block(&mut rng));
        }
        let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
        let all = gemv(&w, rows, k, &x).unwrap();
        let rb = row_bytes(k).unwrap();
        for r in 0..rows {
            let one = gemv(&w[r * rb..(r + 1) * rb], 1, k, &x).unwrap();
            assert_eq!(all[r].to_bits(), one[0].to_bits(), "row {r}");
        }
        // trailing extra bytes beyond rows*rb are ignored
        let mut padded = w.clone();
        padded.extend_from_slice(&[0xFF; 33]);
        assert_eq!(gemv(&padded, rows, k, &x).unwrap(), all);
    }

    #[test]
    fn logits_projection_argmax_agrees_with_reference() {
        let mut rng = Lcg(11);
        let (rows, k) = (64usize, QK_K);
        let mut w = Vec::new();
        for _ in 0..rows {
            w.extend(random_block(&mut rng));
        }
        let x: Vec<f32> = (0..k).map(|_| rng.f()).collect();
        let got = gemv(&w, rows, k, &x).unwrap();
        let (want, _) = reference_gemv(&w, rows, k, &x);
        let am = |v: &[f64]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let g64: Vec<f64> = got.iter().map(|v| f64::from(*v)).collect();
        assert_eq!(am(&g64), am(&want));
    }

    #[test]
    fn reference_decoder_matches_independent_encoder() {
        // Guards the test oracle itself: encode -> reference decode == analytic formula.
        let mut rng = Lcg(99);
        let mut q = [0u8; QK_K];
        for v in q.iter_mut() {
            *v = (rng.next() % 64) as u8;
        }
        let mut sc = [0i8; 16];
        for s in sc.iter_mut() {
            *s = (rng.next() % 255) as u8 as i8;
        }
        let y = reference_dequant(&encode(0.25, &sc, &q));
        for i in 0..QK_K {
            let want = 0.25 * f32::from(sc[i / 16]) * (i32::from(q[i]) - 32) as f32;
            assert_eq!(y[i], want, "i {i}");
        }
    }

    #[test]
    fn non_finite_scale_does_not_panic() {
        let mut b = encode(1.0, &[1; 16], &[40; QK_K]);
        b[208] = 0x00;
        b[209] = 0x7C; // d = +inf
        let r = gemv(&b, 1, QK_K, &vec![1.0; QK_K]).unwrap();
        assert!(r[0].is_infinite() || r[0].is_nan());
    }

    #[test]
    fn errors_never_panic() {
        let b = encode(1.0, &[1; 16], &[33; QK_K]);
        let x = vec![1.0f32; QK_K];
        assert_eq!(gemv(&b, 1, 0, &[]), Err(GemvError::InvalidInnerDim { k: 0 }));
        assert_eq!(gemv(&b, 1, 255, &x[..255]), Err(GemvError::InvalidInnerDim { k: 255 }));
        assert_eq!(gemv(&b, 1, QK_K, &x[..255]), Err(GemvError::ActivationLenMismatch { expected: 256, actual: 255 }));
        assert_eq!(gemv(&b[..209], 1, QK_K, &x), Err(GemvError::TruncatedWeights { needed: 210, actual: 209 }));
        assert_eq!(gemv(&b, 2, QK_K, &x), Err(GemvError::TruncatedWeights { needed: 420, actual: 210 }));
        assert_eq!(gemv(&b, usize::MAX, QK_K, &x), Err(GemvError::SizeOverflow));
        let mut out = [0f32; 3];
        assert_eq!(gemv_into(&b, 1, QK_K, &x, &mut out), Err(GemvError::OutputLenMismatch { expected: 1, actual: 3 }));
        assert_eq!(gemv(&[], 0, QK_K, &x).unwrap(), Vec::<f32>::new());
    }
}
