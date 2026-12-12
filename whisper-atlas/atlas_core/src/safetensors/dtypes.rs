//! Safetensors dtype validation and exact decoding (ATLAS-062).
//!
//! Supported: F32, F16, BF16, I8, U8, I32. Every other dtype string (F64, I64,
//! BOOL, F8_*, empty, wrong case ...) is rejected explicitly with
//! [`DtypeError::Unsupported`]; nothing is silently coerced.
//! Decoding is little-endian, as the safetensors format requires.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StDtype {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DtypeError {
    Unsupported(String),
    ShapeOverflow,
    LengthMismatch { expected: u64, actual: u64 },
    Misaligned { elem_size: usize, len: usize },
}

impl fmt::Display for DtypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(d) => write!(f, "unsupported safetensors dtype {d:?}"),
            Self::ShapeOverflow => write!(f, "shape product overflows u64"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "byte length {actual} does not match expected {expected}")
            }
            Self::Misaligned { elem_size, len } => {
                write!(f, "byte length {len} is not a multiple of element size {elem_size}")
            }
        }
    }
}

impl std::error::Error for DtypeError {}

impl StDtype {
    pub const ALL: [StDtype; 6] = [
        StDtype::F32,
        StDtype::F16,
        StDtype::BF16,
        StDtype::I8,
        StDtype::U8,
        StDtype::I32,
    ];

    /// Parse the exact (case-sensitive) safetensors dtype string.
    pub fn parse(s: &str) -> Result<StDtype, DtypeError> {
        match s {
            "F32" => Ok(StDtype::F32),
            "F16" => Ok(StDtype::F16),
            "BF16" => Ok(StDtype::BF16),
            "I8" => Ok(StDtype::I8),
            "U8" => Ok(StDtype::U8),
            "I32" => Ok(StDtype::I32),
            other => Err(DtypeError::Unsupported(other.to_string())),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            StDtype::F32 => "F32",
            StDtype::F16 => "F16",
            StDtype::BF16 => "BF16",
            StDtype::I8 => "I8",
            StDtype::U8 => "U8",
            StDtype::I32 => "I32",
        }
    }

    pub fn size_bytes(self) -> usize {
        match self {
            StDtype::F32 | StDtype::I32 => 4,
            StDtype::F16 | StDtype::BF16 => 2,
            StDtype::I8 | StDtype::U8 => 1,
        }
    }

    /// Expected byte length for `shape` using checked arithmetic.
    /// A scalar (empty shape) has one element.
    pub fn expected_nbytes(self, shape: &[u64]) -> Result<u64, DtypeError> {
        let mut n: u64 = 1;
        for &d in shape {
            n = n.checked_mul(d).ok_or(DtypeError::ShapeOverflow)?;
        }
        n.checked_mul(self.size_bytes() as u64)
            .ok_or(DtypeError::ShapeOverflow)
    }

    /// Check that `actual_len` bytes is exactly what `shape` requires.
    pub fn validate_len(self, shape: &[u64], actual_len: u64) -> Result<(), DtypeError> {
        let expected = self.expected_nbytes(shape)?;
        if expected == actual_len {
            Ok(())
        } else {
            Err(DtypeError::LengthMismatch { expected, actual: actual_len })
        }
    }

    /// Decode little-endian `bytes` to f32 values (exact for every supported
    /// dtype: F16/BF16 widen losslessly, I8/U8 exactly, I32 rounds to nearest
    /// f32 as `as f32` does).
    pub fn decode_f32(self, bytes: &[u8]) -> Result<Vec<f32>, DtypeError> {
        let sz = self.size_bytes();
        if bytes.len() % sz != 0 {
            return Err(DtypeError::Misaligned { elem_size: sz, len: bytes.len() });
        }
        Ok(match self {
            StDtype::F32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::F16 => bytes
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            StDtype::BF16 => bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            StDtype::I8 => bytes.iter().map(|&b| (b as i8) as f32).collect(),
            StDtype::U8 => bytes.iter().map(|&b| b as f32).collect(),
            StDtype::I32 => bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect(),
        })
    }
}

/// bfloat16 is the top 16 bits of an f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE 754 binary16 -> binary32, exact (handles subnormals, inf, NaN).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalise.
            let mut e: i32 = 0;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let exp32 = (127 - 15 + 1 + e) as u32;
            (sign << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_supported_and_roundtrips_names() {
        for d in StDtype::ALL {
            assert_eq!(StDtype::parse(d.name()).unwrap(), d);
        }
    }

    #[test]
    fn rejects_unsupported_dtypes_explicitly() {
        for bad in ["F64", "I64", "U64", "I16", "U16", "U32", "BOOL", "F8_E4M3", "f32", "bf16", " F32", ""] {
            assert_eq!(StDtype::parse(bad), Err(DtypeError::Unsupported(bad.to_string())), "{bad:?}");
        }
    }

    #[test]
    fn element_sizes() {
        let sizes: Vec<usize> = StDtype::ALL.iter().map(|d| d.size_bytes()).collect();
        assert_eq!(sizes, vec![4, 2, 2, 1, 1, 4]);
    }

    #[test]
    fn f32_known_vector() {
        let mut b = Vec::new();
        for v in [1.0f32, -2.5, 0.15625, 3.4028235e38] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(StDtype::F32.decode_f32(&b).unwrap(), vec![1.0, -2.5, 0.15625, f32::MAX]);
    }

    #[test]
    fn f16_known_vectors() {
        let bits: [u16; 9] = [0x3C00, 0xC000, 0x0000, 0x8000, 0x7BFF, 0x0001, 0x0400, 0x3555, 0xB800];
        let b: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
        let out = StDtype::F16.decode_f32(&b).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.0);
        assert_eq!(out[2], 0.0);
        assert!(out[3] == 0.0 && out[3].is_sign_negative());
        assert_eq!(out[4], 65504.0);
        assert_eq!(out[5], 5.960464477539063e-8); // smallest subnormal 2^-24
        assert_eq!(out[6], 6.103515625e-5); // smallest normal 2^-14
        assert_eq!(out[7], 0.333251953125);
        assert_eq!(out[8], -0.5);
    }

    #[test]
    fn f16_inf_and_nan() {
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn f16_all_bit_patterns_match_reference_formula() {
        // Independent reference: value = (-1)^s * m * 2^e computed in f64.
        for bits in 0u32..=0xFFFF {
            let b = bits as u16;
            let got = f16_to_f32(b);
            let s = if b >> 15 == 1 { -1.0f64 } else { 1.0 };
            let e = ((b >> 10) & 0x1F) as i32;
            let m = (b & 0x3FF) as f64;
            if e == 0x1F {
                if m == 0.0 {
                    assert_eq!(got as f64, s * f64::INFINITY);
                } else {
                    assert!(got.is_nan());
                }
                continue;
            }
            let want = if e == 0 {
                s * m * 2f64.powi(-24)
            } else {
                s * (1.0 + m / 1024.0) * 2f64.powi(e - 15)
            };
            assert_eq!(got as f64, want, "bits {bits:#06x}");
        }
    }

    #[test]
    fn bf16_known_vectors() {
        let bits: [u16; 5] = [0x3F80, 0xC020, 0x0000, 0x7F80, 0x4049];
        let b: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
        let out = StDtype::BF16.decode_f32(&b).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.5);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[3], f32::INFINITY);
        assert_eq!(out[4], 3.140625);
    }

    #[test]
    fn int_known_vectors() {
        assert_eq!(StDtype::I8.decode_f32(&[0x00, 0x7F, 0x80, 0xFF]).unwrap(), vec![0.0, 127.0, -128.0, -1.0]);
        assert_eq!(StDtype::U8.decode_f32(&[0x00, 0x7F, 0x80, 0xFF]).unwrap(), vec![0.0, 127.0, 128.0, 255.0]);
        let b: Vec<u8> = [0i32, 1, -1, 123456, i32::MIN].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(StDtype::I32.decode_f32(&b).unwrap(), vec![0.0, 1.0, -1.0, 123456.0, -2147483648.0]);
    }

    #[test]
    fn misaligned_length_rejected() {
        assert_eq!(StDtype::F32.decode_f32(&[0, 0, 0]), Err(DtypeError::Misaligned { elem_size: 4, len: 3 }));
        assert_eq!(StDtype::F16.decode_f32(&[0]), Err(DtypeError::Misaligned { elem_size: 2, len: 1 }));
        assert_eq!(StDtype::I32.decode_f32(&[0; 5]), Err(DtypeError::Misaligned { elem_size: 4, len: 5 }));
    }

    #[test]
    fn expected_nbytes_and_validate_len() {
        assert_eq!(StDtype::F16.expected_nbytes(&[3, 4]).unwrap(), 24);
        assert_eq!(StDtype::F32.expected_nbytes(&[]).unwrap(), 4); // scalar
        assert_eq!(StDtype::U8.expected_nbytes(&[0, 9]).unwrap(), 0); // empty tensor
        assert!(StDtype::I32.validate_len(&[2, 2], 16).is_ok());
        assert_eq!(
            StDtype::I32.validate_len(&[2, 2], 15),
            Err(DtypeError::LengthMismatch { expected: 16, actual: 15 })
        );
    }

    #[test]
    fn shape_overflow_detected() {
        assert_eq!(StDtype::U8.expected_nbytes(&[u64::MAX, 2]), Err(DtypeError::ShapeOverflow));
        assert_eq!(StDtype::F32.expected_nbytes(&[u64::MAX]), Err(DtypeError::ShapeOverflow));
    }
}
