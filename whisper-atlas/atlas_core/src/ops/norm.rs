//! ATLAS-105: RMSNorm and LayerNorm CPU kernels (FP32).
//!
//! * RMSNorm: `x * rsqrt(mean(x^2) + eps) * w` - no mean subtraction, no
//!   bias (the Llama-family norm).
//! * LayerNorm: `(x - mean(x)) / sqrt(var(x) + eps) * w + b` with the
//!   biased variance (divide by N), matching `F.layer_norm`.
//!
//! Reductions accumulate in f64 so the statistics stay accurate for long
//! rows and large magnitudes, then each output element is produced in f32.
//! Length problems and non-finite/negative `eps` are returned as
//! [`NormError`] values - never panics, never silent truncation.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormError {
    /// Input and weight (or bias) lengths differ.
    LengthMismatch { input: usize, weight: usize },
    /// Row-wise input length is not rows * cols (checked).
    RowLengthMismatch { expected: usize, actual: usize },
    /// rows*cols overflowed usize.
    SizeOverflow,
    /// eps was negative or non-finite.
    InvalidEps,
}

impl fmt::Display for NormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NormError::LengthMismatch { input, weight } => {
                write!(f, "norm length mismatch: input {input}, weight/bias {weight}")
            }
            NormError::RowLengthMismatch { expected, actual } => {
                write!(f, "row-major input has {actual} elements, expected {expected}")
            }
            NormError::SizeOverflow => write!(f, "rows*cols overflows usize"),
            NormError::InvalidEps => write!(f, "eps must be finite and >= 0"),
        }
    }
}

impl std::error::Error for NormError {}

pub type Result<T> = std::result::Result<T, NormError>;

fn check_eps(eps: f32) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(NormError::InvalidEps);
    }
    Ok(())
}

/// RMSNorm over one row: `x * rsqrt(mean(x^2) + eps) * w`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    check_eps(eps)?;
    if x.len() != weight.len() {
        return Err(NormError::LengthMismatch { input: x.len(), weight: weight.len() });
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let mean_sq = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64;
    let scale = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    Ok(x.iter().zip(weight).map(|(v, w)| v * scale * w).collect())
}

/// In-place RMSNorm: rewrites `x` with its normalized values.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) -> Result<()> {
    let out = rms_norm(x, weight, eps)?;
    x.copy_from_slice(&out);
    Ok(())
}

/// LayerNorm over one row with affine weight and bias:
/// `(x - mean) / sqrt(var + eps) * w + b` (biased variance).
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Result<Vec<f32>> {
    check_eps(eps)?;
    if x.len() != weight.len() {
        return Err(NormError::LengthMismatch { input: x.len(), weight: weight.len() });
    }
    if x.len() != bias.len() {
        return Err(NormError::LengthMismatch { input: x.len(), weight: bias.len() });
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
    let var = x.iter().map(|v| {
        let d = f64::from(*v) - mean;
        d * d
    }).sum::<f64>() / n;
    let inv_std = (var + f64::from(eps)).sqrt().recip() as f32;
    let mean_f32 = mean as f32;
    Ok(x.iter().zip(weight).zip(bias).map(|((v, w), b)| (v - mean_f32) * inv_std * w + b).collect())
}

fn check_rows(input_len: usize, rows: usize, cols: usize) -> Result<()> {
    let expected = rows.checked_mul(cols).ok_or(NormError::SizeOverflow)?;
    if input_len != expected {
        return Err(NormError::RowLengthMismatch { expected, actual: input_len });
    }
    Ok(())
}

/// RMSNorm applied independently to each row of a row-major `[rows, cols]`
/// buffer with a shared per-column weight.
pub fn rms_norm_rows(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    check_rows(x.len(), rows, cols)?;
    if weight.len() != cols {
        return Err(NormError::LengthMismatch { input: cols, weight: weight.len() });
    }
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(cols.max(1)) {
        if row.is_empty() { break; }
        out.extend_from_slice(&rms_norm(row, weight, eps)?);
    }
    Ok(out)
}

/// LayerNorm applied independently to each row of a row-major
/// `[rows, cols]` buffer with shared per-column weight/bias.
pub fn layer_norm_rows(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    check_rows(x.len(), rows, cols)?;
    if weight.len() != cols {
        return Err(NormError::LengthMismatch { input: cols, weight: weight.len() });
    }
    if bias.len() != cols {
        return Err(NormError::LengthMismatch { input: cols, weight: bias.len() });
    }
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(cols.max(1)) {
        if row.is_empty() { break; }
        out.extend_from_slice(&layer_norm(row, weight, bias, eps)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f32 = 1e-6;

    fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (g - w).abs();
            assert!(err <= tol, "{what}[{i}]: got {g}, want {w}, |err| {err} > {tol}");
        }
    }

    #[test]
    fn rms_norm_exact_values() {
        // mean(x^2) = 7.5, rsqrt = 0.36514837...
        let got = rms_norm(&[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 1.0, 1.0], 0.0).unwrap();
        assert_close(&got, &[0.36514837, 0.73029674, 1.09544512, 1.46059349], TOL, "rms unit");
        // Weighted: eps effect negligible at 1e-6 scale here.
        let got = rms_norm(&[1.0, 2.0, 3.0, 4.0], &[2.0, 0.5, 1.0, 0.0], 0.0).unwrap();
        assert_close(&got, &[0.73029674, 0.36514837, 1.09544512, 0.0], TOL, "rms weighted");
        // Zeros stay zero for any eps; sign is preserved.
        assert_eq!(rms_norm(&[0.0, 0.0], &[1.0, 1.0], 1e-5).unwrap(), vec![0.0, 0.0]);
        let got = rms_norm(&[-3.0, 3.0], &[1.0, 1.0], 0.0).unwrap();
        assert_close(&got, &[-1.0, 1.0], TOL, "rms sign");
        assert_eq!(rms_norm(&[], &[], 1e-6).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn layer_norm_exact_values() {
        // mean 2.5, biased var 1.25, inv_std 0.89442719...
        let got = layer_norm(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4], &[0.0; 4], 0.0).unwrap();
        assert_close(&got, &[-1.34164079, -0.44721360, 0.44721360, 1.34164079], TOL, "ln plain");
        // Affine transform.
        let got = layer_norm(&[1.0, 2.0, 3.0, 4.0], &[2.0, 1.0, 0.5, 1.0],
                             &[10.0, 0.0, -1.0, 0.5], 0.0).unwrap();
        assert_close(&got, &[7.31671842, -0.44721360, -0.77639320, 1.84164079], TOL, "ln affine");
        // Constant input normalizes to exactly the bias.
        let got = layer_norm(&[5.0, 5.0, 5.0], &[1.0; 3], &[1.0, 2.0, 3.0], 1e-5).unwrap();
        assert_close(&got, &[1.0, 2.0, 3.0], TOL, "ln constant");
    }

    #[test]
    fn rows_and_in_place_agree_with_per_row() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 0.0, -1.0, 2.0, 0.5];
        let w = vec![1.0, 2.0, 1.0, 0.5];
        let rows = rms_norm_rows(&x, 2, 4, &w, 1e-6).unwrap();
        let expect0 = rms_norm(&x[0..4], &w, 1e-6).unwrap();
        let expect1 = rms_norm(&x[4..8], &w, 1e-6).unwrap();
        assert_eq!(&rows[0..4], expect0.as_slice());
        assert_eq!(&rows[4..8], expect1.as_slice());

        let b = vec![0.0; 4];
        let lrows = layer_norm_rows(&x, 2, 4, &w, &b, 1e-6).unwrap();
        assert_eq!(&lrows[0..4], layer_norm(&x[0..4], &w, &b, 1e-6).unwrap().as_slice());

        let mut buf = x.clone();
        for row in buf.chunks_mut(4) {
            rms_norm_in_place(row, &w, 1e-6).unwrap();
        }
        assert_eq!(&buf[0..4], expect0.as_slice());
        assert_eq!(&buf[4..8], expect1.as_slice());
    }

    #[test]
    fn eps_and_large_magnitude_stability() {
        // eps inside the sqrt measurably shrinks a tiny signal.
        let no_eps = rms_norm(&[0.001, -0.001], &[1.0, 1.0], 0.0).unwrap();
        let with_eps = rms_norm(&[0.001, -0.001], &[1.0, 1.0], 1.0).unwrap();
        assert!(with_eps[0].abs() < no_eps[0].abs() * 0.01, "eps must damp: {with_eps:?} vs {no_eps:?}");
        assert_close(&no_eps, &[1.0, -1.0], 1e-6, "tiny rms");

        // Large offsets: LayerNorm centers before scaling; result stays sane.
        let got = layer_norm(&[1.0e4, 1.0e4 + 1.0, 1.0e4 + 2.0], &[1.0; 3], &[0.0; 3], 1e-5).unwrap();
        assert!(got.iter().all(|v| v.is_finite()), "finite: {got:?}");
        assert_close(&got, &[-1.22474487, 0.0, 1.22474487], 1e-5, "ln large offset");
        // RMSNorm on large values: output scale-invariant.
        let got = rms_norm(&[1.0e5, 2.0e5], &[1.0, 1.0], 0.0).unwrap();
        assert_close(&got, &[0.63245553, 1.26491106], TOL, "rms large");
    }

    #[test]
    fn errors_are_returned_not_panicked() {
        assert_eq!(rms_norm(&[1.0, 2.0], &[1.0], 1e-6),
                   Err(NormError::LengthMismatch { input: 2, weight: 1 }));
        assert_eq!(layer_norm(&[1.0], &[1.0, 2.0], &[0.0], 1e-5),
                   Err(NormError::LengthMismatch { input: 1, weight: 2 }));
        assert_eq!(layer_norm(&[1.0], &[1.0], &[0.0, 0.0], 1e-5),
                   Err(NormError::LengthMismatch { input: 1, weight: 2 }));
        assert_eq!(rms_norm(&[1.0], &[1.0], -1.0), Err(NormError::InvalidEps));
        assert_eq!(rms_norm(&[1.0], &[1.0], f32::NAN), Err(NormError::InvalidEps));
        assert_eq!(layer_norm(&[1.0], &[1.0], &[0.0], f32::INFINITY), Err(NormError::InvalidEps));
        assert_eq!(rms_norm_rows(&[1.0, 2.0, 3.0], 2, 2, &[1.0, 1.0], 1e-6),
                   Err(NormError::RowLengthMismatch { expected: 4, actual: 3 }));
        assert!(matches!(rms_norm_rows(&[], usize::MAX, 2, &[1.0, 1.0], 1e-6),
                         Err(NormError::SizeOverflow)));
    }
}
