//! Portable, SIMD-friendly f64 tensor kernels.
//!
//! The kernels use contiguous slices and four-lane unrolled loops so LLVM can
//! vectorize them without architecture-specific intrinsics or unsafe code.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    LengthMismatch { operation: &'static str, left: usize, right: usize },
    InvalidMatrixShape { operation: &'static str, expected: usize, actual: usize },
    DimensionOverflow,
    ZeroNorm,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { operation, left, right } => write!(f, "{operation} requires equal lengths ({left} != {right})"),
            Self::InvalidMatrixShape { operation, expected, actual } => write!(f, "{operation} expected {expected} elements, got {actual}"),
            Self::DimensionOverflow => write!(f, "tensor dimensions overflow addressable size"),
            Self::ZeroNorm => write!(f, "cosine similarity is undefined for a zero vector"),
        }
    }
}

impl std::error::Error for TensorError {}

/// Sum the elementwise products of two equally-sized vectors.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64, TensorError> {
    same_len("dot", a.len(), b.len())?;
    let mut sums = [0.0; 4];
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let j = i * 4;
        sums[0] += a[j] * b[j];
        sums[1] += a[j + 1] * b[j + 1];
        sums[2] += a[j + 2] * b[j + 2];
        sums[3] += a[j + 3] * b[j + 3];
    }
    let mut total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for i in (chunks * 4)..a.len() { total += a[i] * b[i]; }
    Ok(total)
}

/// Cosine similarity for nonempty vectors. Returns an error when either norm is zero.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64, TensorError> {
    same_len("cosine similarity", a.len(), b.len())?;
    if a.is_empty() { return Err(TensorError::ZeroNorm); }
    let aa = dot(a, a)?;
    let bb = dot(b, b)?;
    if aa == 0.0 || bb == 0.0 { return Err(TensorError::ZeroNorm); }
    Ok(dot(a, b)? / (aa.sqrt() * bb.sqrt()))
}

/// Compute `alpha * x + y`, returning a fresh vector.
pub fn saxpy(alpha: f64, x: &[f64], y: &[f64]) -> Result<Vec<f64>, TensorError> {
    same_len("saxpy", x.len(), y.len())?;
    let mut result = vec![0.0; x.len()];
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let j = i * 4;
        result[j] = alpha * x[j] + y[j];
        result[j + 1] = alpha * x[j + 1] + y[j + 1];
        result[j + 2] = alpha * x[j + 2] + y[j + 2];
        result[j + 3] = alpha * x[j + 3] + y[j + 3];
    }
    for i in (chunks * 4)..x.len() { result[i] = alpha * x[i] + y[i]; }
    Ok(result)
}

/// Row-major matrix multiplication: `(rows_a x cols_a) * (cols_a x cols_b)`.
pub fn matmul(a: &[f64], rows_a: usize, cols_a: usize,
              b: &[f64], rows_b: usize, cols_b: usize) -> Result<Vec<f64>, TensorError> {
    let a_len = rows_a.checked_mul(cols_a).ok_or(TensorError::DimensionOverflow)?;
    let b_len = rows_b.checked_mul(cols_b).ok_or(TensorError::DimensionOverflow)?;
    let out_len = rows_a.checked_mul(cols_b).ok_or(TensorError::DimensionOverflow)?;
    if a.len() != a_len { return Err(TensorError::InvalidMatrixShape { operation: "matmul left matrix", expected: a_len, actual: a.len() }); }
    if b.len() != b_len { return Err(TensorError::InvalidMatrixShape { operation: "matmul right matrix", expected: b_len, actual: b.len() }); }
    if cols_a != rows_b { return Err(TensorError::LengthMismatch { operation: "matmul inner dimensions", left: cols_a, right: rows_b }); }

    let mut out = vec![0.0; out_len];
    // i-k-j ordering streams each row of B and the output row contiguously.
    for i in 0..rows_a {
        let out_row = i * cols_b;
        for k in 0..cols_a {
            let aik = a[i * cols_a + k];
            let b_row = k * cols_b;
            let mut j = 0;
            while j + 4 <= cols_b {
                out[out_row + j] += aik * b[b_row + j];
                out[out_row + j + 1] += aik * b[b_row + j + 1];
                out[out_row + j + 2] += aik * b[b_row + j + 2];
                out[out_row + j + 3] += aik * b[b_row + j + 3];
                j += 4;
            }
            while j < cols_b { out[out_row + j] += aik * b[b_row + j]; j += 1; }
        }
    }
    Ok(out)
}

fn same_len(operation: &'static str, left: usize, right: usize) -> Result<(), TensorError> {
    if left == right { Ok(()) } else { Err(TensorError::LengthMismatch { operation, left, right }) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn dot_and_cosine_match_reference_math() {
        let a = [1.0, -2.0, 3.0, 4.0, 5.0];
        let b = [2.0, 3.0, -1.0, 0.5, 2.0];
        close(dot(&a, &b).unwrap(), 2.0 - 6.0 - 3.0 + 2.0 + 10.0);
        let cosine = cosine_similarity(&[1.0, 0.0], &[1.0, 1.0]).unwrap();
        close(cosine, 1.0 / 2.0_f64.sqrt());
    }

    #[test]
    fn saxpy_and_matrix_multiply_match_scalar_reference() {
        assert_eq!(saxpy(2.0, &[1.0, 2.0, 3.0, 4.0, 5.0], &[5.0, 4.0, 3.0, 2.0, 1.0]).unwrap(),
                   vec![7.0, 8.0, 9.0, 10.0, 11.0]);
        let product = matmul(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3,
                             &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2).unwrap();
        assert_eq!(product, vec![58.0, 64.0, 139.0, 154.0]);
        assert_eq!(matmul(&[], 3, 0, &[], 0, 2).unwrap(), vec![0.0; 6]);
    }

    #[test]
    fn shape_errors_and_zero_vector_are_explicit() {
        assert!(matches!(dot(&[1.0], &[]), Err(TensorError::LengthMismatch { .. })));
        assert_eq!(cosine_similarity(&[0.0], &[1.0]), Err(TensorError::ZeroNorm));
        assert!(matches!(matmul(&[1.0], 1, 2, &[1.0], 1, 1), Err(TensorError::InvalidMatrixShape { .. })));
        assert!(matches!(matmul(&[1.0, 2.0], 1, 2, &[1.0], 1, 1), Err(TensorError::LengthMismatch { .. })));
    }
}
