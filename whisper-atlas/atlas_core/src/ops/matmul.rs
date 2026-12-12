//! ATLAS-102: cache-blocked tiled FP32 matmul `C = A @ B^T`.
//!
//! `A` is row-major `[M, K]`, `B` is row-major `[N, K]` (stored transposed
//! relative to the multiply), and the result is row-major `[M, N]`:
//! `C[i, j] = sum_k A[i, k] * B[j, k]`.
//!
//! The kernel walks the contraction dimension in blocks (`kk`) and the
//! output in row/column tiles so the working set of A-rows and B-rows stays
//! cache-resident, and it accumulates into the output tile in place (each
//! tile sees the full sequential `k` range in order, so results are
//! deterministic run-to-run). Block size defaults to 32 and can be tuned
//! per call; any positive block size yields the same result.
//!
//! All shapes are validated with checked arithmetic before any indexing:
//! mismatched inner dimensions, wrong slice lengths, and size overflow are
//! `Err` values, never panics or out-of-bounds reads.

use std::fmt;

/// Default cache tile edge length (in elements along each blocked axis).
pub const DEFAULT_BLOCK: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatmulError {
    /// Slice length does not equal rows*cols (checked multiplication).
    SliceLengthMismatch { which: &'static str, expected: usize, actual: usize },
    /// A dimension product overflowed usize.
    SizeOverflow { which: &'static str },
    /// mapmul_bt_blocked requires block >= 1.
    ZeroBlock,
}

impl fmt::Display for MatmulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatmulError::SliceLengthMismatch { which, expected, actual } => {
                write!(f, "{which} slice has {actual} elements, expected {expected}")
            }
            MatmulError::SizeOverflow { which } => write!(f, "{which} size overflows usize"),
            MatmulError::ZeroBlock => write!(f, "matmul block size must be at least 1"),
        }
    }
}

impl std::error::Error for MatmulError {}

pub type Result<T> = std::result::Result<T, MatmulError>;

fn checked_len(which: &'static str, rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols).ok_or(MatmulError::SizeOverflow { which })
}

/// Cache-blocked `C = A @ B^T` with an explicit tile size.
///
/// * `a`: row-major `[m, k]`
/// * `b`: row-major `[n, k]` (already transposed for the multiply)
/// * returns row-major `[m, n]`
///
/// `block` must be >= 1. Empty dimensions are well-defined: `m == 0` or
/// `n == 0` yields an empty result, `k == 0` yields a zero-filled `[m, n]`.
pub fn matmul_bt_blocked(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    block: usize,
) -> Result<Vec<f32>> {
    if block == 0 {
        return Err(MatmulError::ZeroBlock);
    }
    let a_expected = checked_len("A", m, k)?;
    let b_expected = checked_len("B", n, k)?;
    if a.len() != a_expected {
        return Err(MatmulError::SliceLengthMismatch { which: "A", expected: a_expected, actual: a.len() });
    }
    if b.len() != b_expected {
        return Err(MatmulError::SliceLengthMismatch { which: "B", expected: b_expected, actual: b.len() });
    }
    let c_len = checked_len("C", m, n)?;
    let mut c = vec![0.0f32; c_len];
    if m == 0 || n == 0 || k == 0 {
        return Ok(c);
    }

    // Tile loops: ii/jj bound the output tile, kk bounds the contraction
    // slice applied to that tile. Within a tile the inner loop streams one
    // B row against one A row over the kk slice, which is sequential in
    // both operands (B is stored [N,K], so B^T access stays row-local).
    let mut ii = 0;
    while ii < m {
        let i_end = (ii + block).min(m);
        let mut jj = 0;
        while jj < n {
            let j_end = (jj + block).min(n);
            let mut kk = 0;
            while kk < k {
                let k_end = (kk + block).min(k);
                for i in ii..i_end {
                    let a_row = i * k;
                    let c_row = i * n;
                    for j in jj..j_end {
                        let b_row = j * k;
                        let mut acc = c[c_row + j];
                        for t in kk..k_end {
                            acc += a[a_row + t] * b[b_row + t];
                        }
                        c[c_row + j] = acc;
                    }
                }
                kk = k_end;
            }
            jj = j_end;
        }
        ii = i_end;
    }
    Ok(c)
}

/// `C = A @ B^T` with the default cache tile size.
pub fn matmul_bt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    matmul_bt_blocked(a, b, m, k, n, DEFAULT_BLOCK)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in [-1, 1) (LCG, no external crates).
    fn lcg_values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn reference_f64(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for t in 0..k {
                    acc += f64::from(a[i * k + t]) * f64::from(b[j * k + t]);
                }
                c[i * n + j] = acc;
            }
        }
        c
    }

    #[test]
    fn exact_on_small_integer_inputs() {
        // Integer values: every partial sum is exact in f32, so the tiled
        // kernel must match the reference with zero error (atol 1e-5 gate).
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2,3]
        let b = vec![1.0, 0.0, -1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0]; // [3,3]
        let c = matmul_bt(&a, &b, 2, 3, 3).unwrap();
        assert_eq!(c, vec![-2.0, 4.0, 3.0, -2.0, 13.0, 6.0]);
    }

    #[test]
    fn matches_f64_reference_within_tolerance_any_block() {
        let (m, k, n) = (65usize, 33usize, 17usize); // ragged vs block 32
        let a = lcg_values(m * k, 42);
        let b = lcg_values(n * k, 7);
        let expected = reference_f64(&a, &b, m, k, n);

        let mut first: Option<Vec<f32>> = None;
        for block in [1usize, 3, 32, 64, 10_000] {
            let c = matmul_bt_blocked(&a, &b, m, k, n, block).unwrap();
            assert_eq!(c.len(), m * n);
            let max_err = c.iter().zip(&expected)
                .map(|(got, want)| (f64::from(*got) - *want).abs())
                .fold(0.0f64, f64::max);
            assert!(max_err <= 1e-4, "block {block}: max abs error {max_err} exceeds 1e-4");
            if let Some(prev) = &first {
                assert_eq!(&c, prev, "block {block} must be bit-identical to block 1");
            } else {
                first = Some(c);
            }
        }
        // Default entry point agrees with the blocked kernel.
        assert_eq!(matmul_bt(&a, &b, m, k, n).unwrap(), first.unwrap());
    }

    #[test]
    fn larger_problem_matches_reference() {
        // 130x65 @ 65x49: several tiles on every axis.
        let (m, k, n) = (130usize, 65usize, 49usize);
        let a = lcg_values(m * k, 1234);
        let b = lcg_values(n * k, 987);
        let c = matmul_bt(&a, &b, m, k, n).unwrap();
        let expected = reference_f64(&a, &b, m, k, n);
        let max_err = c.iter().zip(&expected)
            .map(|(got, want)| (f64::from(*got) - *want).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err <= 2e-4, "max abs error {max_err}");
        // Sanity: result is not trivially zero / constant.
        assert!(c.iter().any(|v| *v != c[0]));
    }

    #[test]
    fn degenerate_shapes_and_errors() {
        // k = 0 -> zeros; m or n = 0 -> empty.
        assert_eq!(matmul_bt(&[], &[], 3, 0, 4).unwrap(), vec![0.0; 12]);
        assert_eq!(matmul_bt(&[], &vec![0.0; 20], 0, 5, 4).unwrap(), Vec::<f32>::new());
        assert_eq!(matmul_bt(&vec![0.0; 15], &[], 3, 5, 0).unwrap(), Vec::<f32>::new());

        // Wrong slice length.
        match matmul_bt(&[1.0, 2.0], &[1.0], 1, 2, 1) {
            Err(MatmulError::SliceLengthMismatch { which: "A", expected: 2, actual: 2 }) => {
                unreachable!("lengths match; should have failed on B")
            }
            Err(MatmulError::SliceLengthMismatch { which: "B", expected: 2, actual: 1 }) => {}
            other => panic!("expected B length mismatch, got {other:?}"),
        }
        // Zero block.
        assert_eq!(matmul_bt_blocked(&[1.0], &[1.0], 1, 1, 1, 0), Err(MatmulError::ZeroBlock));
        // Overflow in m*k must error, not wrap.
        assert!(matches!(
            matmul_bt(&[], &[], usize::MAX, 2, 1),
            Err(MatmulError::SizeOverflow { which: "A" })
        ));
    }
}
