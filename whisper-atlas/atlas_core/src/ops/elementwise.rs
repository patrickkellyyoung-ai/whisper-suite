//! ATLAS-104: exact elementwise FP32 math (Add, Mul, Scale, SiLU, GELU)
//! plus the SwiGLU activation.
//!
//! Semantics match the PyTorch references:
//! * `silu(x) = x * sigmoid(x)`, computed in the numerically stable branch
//!   form so extreme inputs saturate instead of overflowing `exp`.
//! * `gelu(x) = x * 0.5 * (1 + erf(x / sqrt(2)))` - the exact (erf) GELU,
//!   PyTorch's default, NOT the tanh approximation. `erf` is evaluated with
//!   the Abramowitz & Stegun 7.1.26 rational approximation (|eps| <= 1.5e-7
//!   on erf, which keeps GELU within the 1e-6 acceptance tolerance).
//! * `swiglu(gate, up) = silu(gate) * up`, the SwiGLU MLP activation.
//!
//! All binary ops validate equal slice lengths and return
//! [`ElementwiseError::LengthMismatch`] instead of panicking or silently
//! truncating. Results are deterministic f32 arithmetic.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementwiseError {
    LengthMismatch { a: usize, b: usize },
}

impl fmt::Display for ElementwiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ElementwiseError::LengthMismatch { a, b } => {
                write!(f, "elementwise length mismatch: left {a}, right {b}")
            }
        }
    }
}

impl std::error::Error for ElementwiseError {}

pub type Result<T> = std::result::Result<T, ElementwiseError>;

fn check_equal(a: &[f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len() {
        return Err(ElementwiseError::LengthMismatch { a: a.len(), b: b.len() });
    }
    Ok(())
}

/// Elementwise `a + b`.
pub fn add(a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
    check_equal(a, b)?;
    Ok(a.iter().zip(b).map(|(x, y)| x + y).collect())
}

/// Elementwise `a * b`.
pub fn mul(a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
    check_equal(a, b)?;
    Ok(a.iter().zip(b).map(|(x, y)| x * y).collect())
}

/// Elementwise `a * scalar`.
pub fn scale(a: &[f32], scalar: f32) -> Vec<f32> {
    a.iter().map(|x| x * scalar).collect()
}

/// Numerically stable sigmoid.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// SiLU / Swish: `x * sigmoid(x)` (beta = 1).
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Error function via Abramowitz & Stegun 7.1.26 (|eps| <= 1.5e-7).
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592
        + t * (-0.284496736
            + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact GELU (erf form), matching PyTorch's default `F.gelu`.
#[inline]
pub fn gelu(x: f32) -> f32 {
    x * 0.5 * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// SwiGLU activation: `silu(gate) * up`, elementwise.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>> {
    check_equal(gate, up)?;
    Ok(gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect())
}

/// Apply SiLU elementwise into a new vector.
pub fn silu_vec(a: &[f32]) -> Vec<f32> {
    a.iter().map(|x| silu(*x)).collect()
}

/// Apply GELU elementwise into a new vector.
pub fn gelu_vec(a: &[f32]) -> Vec<f32> {
    a.iter().map(|x| gelu(*x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: f32, want: f32, tol: f32, what: &str) {
        let err = (got - want).abs();
        assert!(err <= tol, "{what}: got {got}, want {want}, |err| {err} > {tol}");
    }

    // Reference values below are the PyTorch F.silu / F.gelu / SwiGLU outputs
    // for these inputs (computed in float64, rounded to f32), tolerance 1e-6.
    const TOL: f32 = 1e-6;

    #[test]
    fn add_mul_scale_exact() {
        assert_eq!(add(&[1.0, -2.0, 0.5], &[3.0, 2.0, 0.25]).unwrap(), vec![4.0, 0.0, 0.75]);
        assert_eq!(mul(&[1.5, -2.0, 0.0], &[2.0, 0.5, 7.0]).unwrap(), vec![3.0, -1.0, 0.0]);
        assert_eq!(scale(&[1.0, -4.0, 2.5], 0.5), vec![0.5, -2.0, 1.25]);
        assert_eq!(add(&[], &[]).unwrap(), Vec::<f32>::new());
        assert_eq!(scale(&[], 3.0), Vec::<f32>::new());
    }

    #[test]
    fn silu_matches_reference_and_saturates_safely() {
        assert_close(silu(0.0), 0.0, TOL, "silu(0)");
        assert_close(silu(1.0), 0.7310585786300049, TOL, "silu(1)");
        assert_close(silu(-1.0), -0.2689414213699951, TOL, "silu(-1)");
        assert_close(silu(2.0), 1.7615941559557646, TOL, "silu(2)");
        assert_close(silu(-2.0), -0.2384058440442353, TOL, "silu(-2)");
        assert_close(silu(0.5), 0.3112296656009273, TOL, "silu(0.5)");
        // Extreme inputs: saturates to x / 0 without NaN or overflow.
        assert_eq!(silu(100.0), 100.0);
        assert!(silu(-100.0).abs() < 1e-30, "silu(-100)={}", silu(-100.0));
        assert!(silu(1000.0).is_finite() && silu(-1000.0).is_finite());
        assert_eq!(sigmoid(0.0), 0.5);
    }

    #[test]
    fn gelu_exact_matches_reference() {
        assert_close(gelu(0.0), 0.0, TOL, "gelu(0)");
        assert_close(gelu(1.0), 0.8413447460685429, TOL, "gelu(1)");
        assert_close(gelu(-1.0), -0.15865525393145707, TOL, "gelu(-1)");
        assert_close(gelu(2.0), 1.9544997361036416, TOL, "gelu(2)");
        assert_close(gelu(-2.0), -0.04550026389635842, TOL, "gelu(-2)");
        assert_close(gelu(0.5), 0.34573123063700655, TOL, "gelu(0.5)");
        assert_close(gelu(-0.5), -0.15426876936299345, TOL, "gelu(-0.5)");
        assert_close(gelu(3.0), 2.995950305738461, 2e-6, "gelu(3)");
        // Large |x|: gelu(x) -> x for x>>0, -> 0- for x<<0.
        assert_close(gelu(10.0), 10.0, 1e-5, "gelu(10)");
        assert!(gelu(-10.0).abs() < 1e-15, "gelu(-10)={}", gelu(-10.0));
    }

    #[test]
    fn swiglu_and_length_errors() {
        let got = swiglu(&[0.0, 1.0, -1.0, 2.0], &[5.0, 2.0, 3.0, 1.0]).unwrap();
        assert_close(got[0], 0.0, TOL, "swiglu[0]");
        assert_close(got[1], 1.4621171572600098, TOL, "swiglu[1] = silu(1)*2");
        assert_close(got[2], -0.8068242641099853, TOL, "swiglu[2] = silu(-1)*3");
        assert_close(got[3], 1.7615941559557646, TOL, "swiglu[3] = silu(2)*1");

        assert_eq!(add(&[1.0], &[1.0, 2.0]),
                   Err(ElementwiseError::LengthMismatch { a: 1, b: 2 }));
        assert_eq!(mul(&[1.0, 2.0], &[1.0]),
                   Err(ElementwiseError::LengthMismatch { a: 2, b: 1 }));
        assert_eq!(swiglu(&[], &[1.0]),
                   Err(ElementwiseError::LengthMismatch { a: 0, b: 1 }));

        // Vector helpers agree with the scalar functions elementwise.
        let xs = vec![-1.0, 0.0, 1.0];
        assert_eq!(silu_vec(&xs), xs.iter().map(|x| silu(*x)).collect::<Vec<_>>());
        assert_eq!(gelu_vec(&xs), xs.iter().map(|x| gelu(*x)).collect::<Vec<_>>());
    }
}
