//! ATLAS-112: MatMul dtype dispatch router.
//!
//! Routes `C = A @ W^T` by the WEIGHT dtype - F32, F16, Q8_0, Q4_0 -
//! dequantizing the weight rows on the fly and delegating the multiply to
//! the cache-blocked FP32 kernel ([`super::matmul`]). Activations are
//! always FP32.
//!
//! Unsupported dtypes are rejected EXPLICITLY ([`DispatchError::UnsupportedDtype`])
//! before any weight bytes are read: there is no silent cast, no fallback
//! reinterpretation, and no "treat unknown as F32" path.

use std::fmt;

use super::embed::f16_bits_to_f32;
use super::matmul::{matmul_bt, MatmulError};

/// Weight dtypes the dispatcher can route. `Unknown` preserves any other
/// raw GGML id so it can be rejected by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    F32,
    F16,
    Q8_0,
    Q4_0,
    Unknown(u32),
}

impl WeightDtype {
    /// Map a raw GGML dtype id to a routable dtype (or `Unknown(id)`).
    pub fn from_ggml_id(id: u32) -> Self {
        match id {
            0 => WeightDtype::F32,
            1 => WeightDtype::F16,
            8 => WeightDtype::Q8_0,
            2 => WeightDtype::Q4_0,
            other => WeightDtype::Unknown(other),
        }
    }

    pub fn as_ggml_id(self) -> u32 {
        match self {
            WeightDtype::F32 => 0,
            WeightDtype::F16 => 1,
            WeightDtype::Q4_0 => 2,
            WeightDtype::Q8_0 => 8,
            WeightDtype::Unknown(id) => id,
        }
    }

    pub fn is_supported(self) -> bool {
        !matches!(self, WeightDtype::Unknown(_))
    }

    /// Bytes needed for an `[n, k]` weight matrix under this dtype.
    /// `None` for unsupported dtypes (and on overflow handled by callers
    /// via checked arithmetic in `weight_nbytes`).
    pub fn row_bytes(self, k: usize) -> Option<usize> {
        match self {
            WeightDtype::F32 => k.checked_mul(4),
            WeightDtype::F16 => k.checked_mul(2),
            WeightDtype::Q8_0 => (k % 32 == 0).then(|| (k / 32).checked_mul(34))?,
            WeightDtype::Q4_0 => (k % 32 == 0).then(|| (k / 32).checked_mul(18))?,
            WeightDtype::Unknown(_) => None,
        }
    }
}

/// The concrete kernel a dtype routes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    MatmulFp32,
    MatmulWeightF16,
    MatmulWeightQ8_0,
    MatmulWeightQ4_0,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchError {
    /// GGML dtype id with no kernel behind it - rejected explicitly.
    UnsupportedDtype(u32),
    /// K is not a multiple of the 32-value quantization block.
    InvalidInnerDim { k: usize, dtype: WeightDtype },
    /// Weight byte slice shorter than the [n,k] matrix requires.
    TruncatedWeights { needed: usize, actual: usize },
    /// Dimension product overflowed usize.
    SizeOverflow,
    /// The underlying FP32 kernel rejected the shapes.
    Matmul(MatmulError),
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DispatchError::UnsupportedDtype(id) => {
                write!(f, "unsupported weight dtype GGML id {id}: no kernel routed, refusing to cast")
            }
            DispatchError::InvalidInnerDim { k, dtype } => {
                write!(f, "inner dim K={k} is not a multiple of the 32-value block for {dtype:?}")
            }
            DispatchError::TruncatedWeights { needed, actual } => {
                write!(f, "weight bytes truncated: need {needed}, have {actual}")
            }
            DispatchError::SizeOverflow => write!(f, "dispatched matmul size overflows usize"),
            DispatchError::Matmul(e) => write!(f, "matmul kernel error: {e}"),
        }
    }
}

impl std::error::Error for DispatchError {}

impl From<MatmulError> for DispatchError {
    fn from(e: MatmulError) -> Self {
        DispatchError::Matmul(e)
    }
}

pub type Result<T> = std::result::Result<T, DispatchError>;

/// Select the kernel for a weight dtype. Unsupported ids error here -
/// this is the single gate every dispatched matmul passes through.
pub fn select_kernel(dtype: WeightDtype) -> Result<KernelKind> {
    Ok(match dtype {
        WeightDtype::F32 => KernelKind::MatmulFp32,
        WeightDtype::F16 => KernelKind::MatmulWeightF16,
        WeightDtype::Q8_0 => KernelKind::MatmulWeightQ8_0,
        WeightDtype::Q4_0 => KernelKind::MatmulWeightQ4_0,
        WeightDtype::Unknown(id) => return Err(DispatchError::UnsupportedDtype(id)),
    })
}

fn weight_nbytes(dtype: WeightDtype, n: usize, k: usize) -> Result<usize> {
    if matches!(dtype, WeightDtype::Q8_0 | WeightDtype::Q4_0) && k % 32 != 0 {
        return Err(DispatchError::InvalidInnerDim { k, dtype });
    }
    let row = dtype.row_bytes(k).ok_or(DispatchError::SizeOverflow)?;
    n.checked_mul(row).ok_or(DispatchError::SizeOverflow)
}

/// Dequantize an `[n, k]` weight matrix (in `weights` bytes) to FP32 rows.
pub fn dequantize_weights(weights: &[u8], n: usize, k: usize, dtype: WeightDtype) -> Result<Vec<f32>> {
    select_kernel(dtype)?; // explicit unsupported-dtype rejection first
    let needed = weight_nbytes(dtype, n, k)?;
    if weights.len() < needed {
        return Err(DispatchError::TruncatedWeights { needed, actual: weights.len() });
    }
    let bytes = &weights[..needed];
    Ok(match dtype {
        WeightDtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        WeightDtype::F16 => bytes
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        WeightDtype::Q8_0 => {
            let mut out = Vec::with_capacity(n * k);
            for block in bytes.chunks_exact(34) {
                let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for &raw in &block[2..34] {
                    out.push(scale * f32::from(raw as i8));
                }
            }
            out
        }
        WeightDtype::Q4_0 => {
            let mut out = Vec::with_capacity(n * k);
            for block in bytes.chunks_exact(18) {
                let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for &byte in &block[2..18] {
                    // Low nibble first, then high; signed 4-bit values.
                    for nib in [byte & 0x0f, byte >> 4] {
                        let v = if nib < 8 { nib as i32 } else { nib as i32 - 16 };
                        out.push(scale * v as f32);
                    }
                }
            }
            out
        }
        WeightDtype::Unknown(id) => return Err(DispatchError::UnsupportedDtype(id)),
    })
}

/// Dispatched `C = A @ W^T`: `a` is FP32 `[m, k]`, `weights` holds the
/// `[n, k]` matrix in `dtype`'s storage format. Unsupported dtypes fail
/// before a single weight byte is interpreted.
pub fn matmul_bt_dispatched(
    a: &[f32],
    weights: &[u8],
    m: usize,
    k: usize,
    n: usize,
    dtype: WeightDtype,
) -> Result<Vec<f32>> {
    let _kernel = select_kernel(dtype)?;
    let w = dequantize_weights(weights, n, k, dtype)?;
    Ok(matmul_bt(a, &w, m, k, n)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul::matmul_bt;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: len");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tol, "{what}[{i}]: got {g} want {w}");
        }
    }

    #[test]
    fn routes_all_supported_dtypes_to_correct_results() {
        // A = identity-ish [2,4]; expected C computed by hand per dtype.
        let a = vec![1.0, 0.0, 2.0, -1.0, 0.5, 1.0, 0.0, 3.0]; // [2,4]
        let w_f32 = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0]; // [2,4]
        let expect = matmul_bt(&a, &w_f32, 2, 4, 2).unwrap();
        close(&matmul_bt_dispatched(&a, &f32_bytes(&w_f32), 2, 4, 2, WeightDtype::F32).unwrap(),
              &expect, 0.0, "F32 route");

        // F16 weights: 1.0=0x3C00, 2.0=0x4000, 3.0=0x4200, 4.0=0x4400,
        // -1.0=0xBC00, 0.0=0x0000 (second row reuses 1.0/2.0 patterns).
        let half = |vals: &[u16]| vals.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>();
        let w16 = half(&[0x3C00, 0x4000, 0x4200, 0x4400, 0xBC00, 0x0000, 0x3C00, 0x4000]);
        close(&matmul_bt_dispatched(&a, &w16, 2, 4, 2, WeightDtype::F16).unwrap(),
              &expect, 0.0, "F16 route");

        // Kernel selection is explicit per dtype.
        assert_eq!(select_kernel(WeightDtype::F32).unwrap(), KernelKind::MatmulFp32);
        assert_eq!(select_kernel(WeightDtype::F16).unwrap(), KernelKind::MatmulWeightF16);
        assert_eq!(select_kernel(WeightDtype::Q8_0).unwrap(), KernelKind::MatmulWeightQ8_0);
        assert_eq!(select_kernel(WeightDtype::Q4_0).unwrap(), KernelKind::MatmulWeightQ4_0);
    }

    #[test]
    fn q8_and_q4_routes_match_dequantized_reference() {
        // K=32, A = all ones [1,32] -> C = row sums of dequantized W.
        let a = vec![1.0f32; 32];
        // Q8_0: scale 0.5, values pattern [8, -4, 2, 0...] -> 4 + -2 + 1 = 3 per row.
        let mut q8 = Vec::new();
        q8.extend_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        let mut vals = vec![0i8; 32];
        vals[0] = 8; vals[1] = -4; vals[2] = 2;
        q8.extend(vals.iter().map(|v| *v as u8));
        let got = matmul_bt_dispatched(&a, &q8, 1, 32, 1, WeightDtype::Q8_0).unwrap();
        close(&got, &[3.0], 0.0, "Q8 route");

        // Q4_0: scale 1.0 (0x3C00); nibbles encode [1, -2, 3, -4, 0...]:
        // byte0 = lo 1 | hi(-2 & 0xF=0xE)<<4 = 0xE1; byte1 = 3 | (-4&0xF=0xC)<<4 = 0xC3.
        let mut q4 = Vec::new();
        q4.extend_from_slice(&0x3C00u16.to_le_bytes());
        q4.push(0xE1);
        q4.push(0xC3);
        q4.extend_from_slice(&[0u8; 14]);
        let got = matmul_bt_dispatched(&a, &q4, 1, 32, 1, WeightDtype::Q4_0).unwrap();
        close(&got, &[1.0 - 2.0 + 3.0 - 4.0], 0.0, "Q4 route");

        // Dequantize agrees with dispatch input decoding.
        let dq = dequantize_weights(&q4, 1, 32, WeightDtype::Q4_0).unwrap();
        assert_eq!(&dq[..4], &[1.0, -2.0, 3.0, -4.0]);
    }

    #[test]
    fn unsupported_dtype_fails_explicitly_never_casts() {
        for id in [3u32, 7, 24, 30, 999] {
            // Note: 24 (I8) and 30 (BF16) are real GGML ids but have no
            // kernel routed here - they must fail by name, not silently
            // reinterpret bytes as F32.
            let dtype = WeightDtype::from_ggml_id(id);
            assert_eq!(select_kernel(dtype), Err(DispatchError::UnsupportedDtype(id)), "id {id}");
            assert_eq!(matmul_bt_dispatched(&[1.0], &[0u8; 64], 1, 4, 1, dtype),
                       Err(DispatchError::UnsupportedDtype(id)), "id {id} dispatch");
            assert_eq!(dequantize_weights(&[0u8; 64], 1, 4, dtype),
                       Err(DispatchError::UnsupportedDtype(id)), "id {id} dequantize");
        }
        assert!(WeightDtype::from_ggml_id(0).is_supported());
        assert!(!WeightDtype::Unknown(42).is_supported());
        assert_eq!(WeightDtype::Q8_0.as_ggml_id(), 8);
        assert_eq!(WeightDtype::from_ggml_id(8), WeightDtype::Q8_0);
    }

    #[test]
    fn shape_and_truncation_errors() {
        // Quantized K must be a whole number of 32-value blocks.
        assert_eq!(matmul_bt_dispatched(&[1.0; 33], &[0u8; 512], 1, 33, 1, WeightDtype::Q8_0),
                   Err(DispatchError::InvalidInnerDim { k: 33, dtype: WeightDtype::Q8_0 }));
        assert_eq!(matmul_bt_dispatched(&[1.0; 33], &[0u8; 512], 1, 33, 1, WeightDtype::Q4_0),
                   Err(DispatchError::InvalidInnerDim { k: 33, dtype: WeightDtype::Q4_0 }));
        // Truncated F32 weights: [2,4] needs 32 bytes, 10 given.
        assert_eq!(matmul_bt_dispatched(&vec![1.0; 8], &[0u8; 10], 2, 4, 2, WeightDtype::F32),
                   Err(DispatchError::TruncatedWeights { needed: 32, actual: 10 }));
        // Activation length mismatch surfaces from the kernel, wrapped.
        match matmul_bt_dispatched(&[1.0], &f32_bytes(&[1.0, 2.0]), 1, 2, 1, WeightDtype::F32) {
            Err(DispatchError::Matmul(MatmulError::SliceLengthMismatch { which: "A", .. })) => {}
            other => panic!("expected wrapped A mismatch, got {other:?}"),
        }
    }
}
