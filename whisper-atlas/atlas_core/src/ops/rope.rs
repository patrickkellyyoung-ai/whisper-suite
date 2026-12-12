//! ATLAS-106: Rotary Position Embedding (RoPE) CPU kernel.
//!
//! Applies HF-style rotary embeddings to a buffer laid out as
//! `[seq_len, n_heads, head_dim]` (row-major). Dimensions are rotated in
//! adjacent pairs `(2i, 2i+1)` by angle
//! `pos * theta^(-2i / head_dim)`, where `pos = start_pos + seq_index`:
//!
//! ```text
//! out[2i]   = x[2i]  * cos(angle) - x[2i+1] * sin(angle)
//! out[2i+1] = x[2i]  * sin(angle) + x[2i+1] * cos(angle)
//! ```
//!
//! `theta` is configurable (10000.0 for Llama-family models) and
//! `start_pos` provides the position offset for incremental decoding.
//! An odd trailing dimension (when `head_dim` is odd) has no pair and is
//! passed through unchanged. All shape/theta problems are [`RopeError`]
//! values; nothing panics on bad input.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RopeError {
    /// head_dim == 0.
    ZeroHeadDim,
    /// theta is not finite or <= 0.
    InvalidTheta,
    /// Buffer length is not seq_len * n_heads * head_dim (checked).
    LengthMismatch { expected: usize, actual: usize },
    /// Dimension product overflowed usize.
    SizeOverflow,
}

impl fmt::Display for RopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RopeError::ZeroHeadDim => write!(f, "head_dim must be at least 1"),
            RopeError::InvalidTheta => write!(f, "rope theta must be finite and > 0"),
            RopeError::LengthMismatch { expected, actual } => {
                write!(f, "rope buffer has {actual} elements, expected {expected}")
            }
            RopeError::SizeOverflow => write!(f, "rope dimension product overflows usize"),
        }
    }
}

impl std::error::Error for RopeError {}

pub type Result<T> = std::result::Result<T, RopeError>;

fn check_theta(theta: f32) -> Result<()> {
    if !theta.is_finite() || theta <= 0.0 {
        return Err(RopeError::InvalidTheta);
    }
    Ok(())
}

/// Inverse frequency of pair `i` (0-based) within a head of dimension
/// `head_dim`: `theta^(-2i / head_dim)`.
pub fn inv_freq(pair: usize, head_dim: usize, theta: f32) -> f32 {
    let exponent = -2.0 * pair as f32 / head_dim as f32;
    theta.powf(exponent)
}

/// Rotate one head vector (length `head_dim`) in place at absolute
/// position `position`.
pub fn apply_rope_single(x: &mut [f32], position: usize, theta: f32) -> Result<()> {
    check_theta(theta)?;
    let head_dim = x.len();
    if head_dim == 0 {
        return Err(RopeError::ZeroHeadDim);
    }
    let pos = position as f32;
    let pairs = head_dim / 2;
    for i in 0..pairs {
        let angle = pos * inv_freq(i, head_dim, theta);
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * cos - b * sin;
        x[2 * i + 1] = a * sin + b * cos;
    }
    Ok(())
}

/// Apply RoPE to a `[seq_len, n_heads, head_dim]` row-major buffer in
/// place. `start_pos` is the absolute position of sequence index 0
/// (0 for a full prefill, incremented during incremental decoding).
pub fn apply_rope(
    x: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    start_pos: usize,
    theta: f32,
) -> Result<()> {
    check_theta(theta)?;
    if head_dim == 0 {
        return Err(RopeError::ZeroHeadDim);
    }
    let per_seq = n_heads
        .checked_mul(head_dim)
        .ok_or(RopeError::SizeOverflow)?;
    let expected = seq_len
        .checked_mul(per_seq)
        .ok_or(RopeError::SizeOverflow)?;
    if x.len() != expected {
        return Err(RopeError::LengthMismatch { expected, actual: x.len() });
    }
    let head_elems = head_dim;
    for s in 0..seq_len {
        let position = start_pos + s;
        for h in 0..n_heads {
            let base = (s * n_heads + h) * head_elems;
            apply_rope_single(&mut x[base..base + head_elems], position, theta)?;
        }
        let _ = per_seq;
    }
    Ok(())
}

/// Allocate-and-apply convenience wrapper returning a new buffer.
pub fn apply_rope_owned(
    x: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    start_pos: usize,
    theta: f32,
) -> Result<Vec<f32>> {
    let mut out = x.to_vec();
    apply_rope(&mut out, seq_len, n_heads, head_dim, start_pos, theta)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (g - w).abs();
            assert!(err <= tol, "{what}[{i}]: got {g}, want {w}, |err| {err} > {tol}");
        }
    }

    /// Independent f64 reference for a single pair rotation.
    fn ref_pair(a: f32, b: f32, angle: f64) -> (f32, f32) {
        let (s, c) = angle.sin_cos();
        ((f64::from(a) * c - f64::from(b) * s) as f32,
         (f64::from(a) * s + f64::from(b) * c) as f32)
    }

    #[test]
    fn position_zero_is_identity() {
        let mut x = vec![1.0, -2.0, 3.5, 0.25, -0.75, 9.0];
        let orig = x.clone();
        apply_rope_single(&mut x, 0, 10000.0).unwrap();
        assert_close(&x, &orig, 0.0, "pos0 identity");

        let mut buf = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let orig = buf.clone();
        apply_rope(&mut buf, 2, 2, 2, 0, 500_000.0).unwrap();
        // Sequence row 0 sits at position 0 (both heads unchanged);
        // row 1 is rotated at position 1.
        assert_close(&buf[0..4], &orig[0..4], 0.0, "pos0 batched identity");
        let mut expect = orig[4..6].to_vec();
        apply_rope_single(&mut expect, 1, 500_000.0).unwrap();
        assert_close(&buf[4..6], &expect, 0.0, "pos1 batched row");
    }

    #[test]
    fn known_rotations_at_positions_1_17_128() {
        // head_dim=2: the single pair has inv_freq = theta^0 = 1, so the
        // angle is exactly `pos` radians for any theta.
        let (a, b) = (3.0f32, -1.0f32);
        // pos 1: cos(1)=0.540302306, sin(1)=0.841470985 (hardcoded anchors).
        let mut x = vec![a, b];
        apply_rope_single(&mut x, 1, 10000.0).unwrap();
        assert_close(&x, &[3.0 * 0.540302306 - (-1.0) * 0.841470985,
                           3.0 * 0.841470985 + (-1.0) * 0.540302306], 1e-6, "pos1 dim2");
        for pos in [17usize, 128] {
            let mut v = vec![a, b];
            apply_rope_single(&mut v, pos, 10000.0).unwrap();
            let (ea, eb) = ref_pair(a, b, f64::from(pos as u32));
            assert_close(&v, &[ea, eb], 1e-5, "pos17/128 dim2");
            // Rotation preserves the pair's norm.
            let n0 = a * a + b * b;
            let n1 = v[0] * v[0] + v[1] * v[1];
            assert!((n0 - n1).abs() < 1e-4, "norm preserved at pos {pos}: {n0} vs {n1}");
        }
    }

    #[test]
    fn frequencies_follow_theta_scaling() {
        // head_dim=4, theta=10000: pair0 angle=pos, pair1 angle=pos*10000^(-1/2)=pos*0.01.
        let x0 = vec![1.0, 2.0, 3.0, 4.0];
        let mut x = x0.clone();
        apply_rope_single(&mut x, 128, 10000.0).unwrap();
        let (p0a, p0b) = ref_pair(1.0, 2.0, 128.0);
        let (p1a, p1b) = ref_pair(3.0, 4.0, 1.28);
        assert_close(&x, &[p0a, p0b, p1a, p1b], 1e-5, "theta scaling pos128");

        // A different theta changes pair 1 but not pair 0.
        let mut y = x0.clone();
        apply_rope_single(&mut y, 128, 500.0).unwrap();
        let (_, e_b) = ref_pair(1.0, 2.0, 128.0);
        assert_close(&y[0..2], &[p0a, e_b], 1e-5, "pair0 theta-independent");
        assert!((y[2] - p1a).abs() > 1e-3, "pair1 must depend on theta: {y:?} vs {x:?}");
        assert_eq!(inv_freq(0, 64, 10000.0), 1.0);
        assert!((inv_freq(1, 4, 10000.0) - 0.01).abs() <= 1e-7,
                "inv_freq pair1 dim4 = {}", inv_freq(1, 4, 10000.0));
    }

    #[test]
    fn batched_layout_heads_and_position_offset() {
        // [seq=3, heads=2, dim=4]; offset start_pos=17 -> positions 17,18,19.
        let theta = 10_000.0f32;
        let mut buf: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let orig = buf.clone();
        apply_rope(&mut buf, 3, 2, 4, 17, theta).unwrap();

        // Each (seq, head) slice must equal the single-vector kernel at
        // its absolute position, and heads must not bleed into each other.
        for s in 0..3 {
            for h in 0..2 {
                let base = (s * 2 + h) * 4;
                let mut expect = orig[base..base + 4].to_vec();
                apply_rope_single(&mut expect, 17 + s, theta).unwrap();
                assert_close(&buf[base..base + 4], &expect, 0.0, "batched equals single");
            }
        }
        // Odd trailing dim passes through unchanged.
        let mut odd = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        apply_rope_single(&mut odd, 9, theta).unwrap();
        assert_eq!(odd[4], 5.0, "odd trailing dim unchanged");
    }

    #[test]
    fn errors_are_returned_not_panicked() {
        let mut x = vec![1.0, 2.0];
        assert_eq!(apply_rope_single(&mut x, 1, 0.0), Err(RopeError::InvalidTheta));
        assert_eq!(apply_rope_single(&mut x, 1, -10.0), Err(RopeError::InvalidTheta));
        assert_eq!(apply_rope_single(&mut x, 1, f32::NAN), Err(RopeError::InvalidTheta));
        assert_eq!(apply_rope_single(&mut x, 1, f32::INFINITY), Err(RopeError::InvalidTheta));
        assert_eq!(apply_rope_single(&mut [], 1, 10000.0), Err(RopeError::ZeroHeadDim));
        assert_eq!(apply_rope(&mut vec![1.0], 1, 1, 4, 0, 10000.0),
                   Err(RopeError::LengthMismatch { expected: 4, actual: 1 }));
        assert_eq!(apply_rope(&mut vec![], 1, 1, 0, 0, 10000.0), Err(RopeError::ZeroHeadDim));
        assert!(matches!(apply_rope(&mut vec![], usize::MAX, 2, 2, 0, 10000.0),
                         Err(RopeError::SizeOverflow)));
        // Owned wrapper agrees with in-place.
        let src = vec![1.0, 2.0, 3.0, 4.0];
        let mut expect = src.clone();
        apply_rope_single(&mut expect, 5, 10000.0).unwrap();
        assert_eq!(apply_rope_owned(&src, 1, 1, 4, 5, 10000.0).unwrap(), expect);
    }
}
