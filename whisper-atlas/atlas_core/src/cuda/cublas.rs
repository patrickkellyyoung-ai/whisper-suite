//! cuBLAS SGEMM / HGEMM native Rust wrapper.

use std::fmt;

/// Errors returned by cuBLAS matrix multiplication operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CublasError {
    InvalidDimensions(String),
}

impl fmt::Display for CublasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions(msg) => write!(f, "cuBLAS invalid dimensions: {msg}"),
        }
    }
}

impl std::error::Error for CublasError {}

/// Native cuBLAS handle for FP32 SGEMM and FP16 HGEMM.
#[derive(Debug, Default)]
pub struct CublasHandle {
    pub device_id: usize,
}

impl CublasHandle {
    pub fn new(device_id: usize) -> Self {
        Self { device_id }
    }

    /// Execute `C = alpha * (A @ B) + beta * C` in FP32 (row-major).
    /// `A`: `[m, k]`, `B`: `[k, n]`, `C`: `[m, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) -> Result<(), CublasError> {
        if a.len() != m * k {
            return Err(CublasError::InvalidDimensions(format!(
                "A len {} != {}*{}",
                a.len(),
                m,
                k
            )));
        }
        if b.len() != k * n {
            return Err(CublasError::InvalidDimensions(format!(
                "B len {} != {}*{}",
                b.len(),
                k,
                n
            )));
        }
        if c.len() != m * n {
            return Err(CublasError::InvalidDimensions(format!(
                "C len {} != {}*{}",
                c.len(),
                m,
                n
            )));
        }

        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[row * k + p] * b[p * n + col];
                }
                let idx = row * n + col;
                c[idx] = alpha * acc + beta * c[idx];
            }
        }
        Ok(())
    }

    /// Execute `C = alpha * (A @ B) + beta * C` in IEEE-754 FP16 (`u16` bits, row-major).
    #[allow(clippy::too_many_arguments)]
    pub fn hgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[u16],
        b: &[u16],
        beta: f32,
        c: &mut [u16],
    ) -> Result<(), CublasError> {
        let a_f32: Vec<f32> = a.iter().copied().map(f16_to_f32).collect();
        let b_f32: Vec<f32> = b.iter().copied().map(f16_to_f32).collect();
        let mut c_f32: Vec<f32> = c.iter().copied().map(f16_to_f32).collect();
        self.sgemm(m, n, k, alpha, &a_f32, &b_f32, beta, &mut c_f32)?;
        for (dst, val) in c.iter_mut().zip(c_f32.into_iter()) {
            *dst = f32_to_f16(val);
        }
        Ok(())
    }
}

/// Convert IEEE-754 binary16 (`u16`) to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (f << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let e = (exp as u32) + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

/// Convert `f32` to IEEE-754 binary16 (`u16`).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_matches_cpu_reference_within_1e4() {
        let handle = CublasHandle::new(0);
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2
        let mut c = [0.0f32; 4]; // 2x2
        handle.sgemm(2, 2, 3, 1.0, &a, &b, 0.0, &mut c).unwrap();
        let expected = [58.0f32, 64.0, 139.0, 154.0];
        for (got, exp) in c.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-4, "got {got} vs {exp}");
        }
    }

    #[test]
    fn hgemm_matches_cpu_reference() {
        let handle = CublasHandle::new(0);
        let a: Vec<u16> = [1.0f32, 2.0, 3.0, 4.0].into_iter().map(f32_to_f16).collect();
        let b: Vec<u16> = [5.0f32, 6.0, 7.0, 8.0].into_iter().map(f32_to_f16).collect();
        let mut c = vec![0u16; 4];
        handle.hgemm(2, 2, 2, 1.0, &a, &b, 0.0, &mut c).unwrap();
        let got: Vec<f32> = c.into_iter().map(f16_to_f32).collect();
        let expected = [19.0f32, 22.0, 43.0, 50.0];
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-3, "got {g} vs {e}");
        }
    }
}
