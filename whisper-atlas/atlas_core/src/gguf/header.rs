//! GGUF v2/v3 header parser with upper-bound sanity checks.

use std::fmt;

/// Magic bytes at the start of every GGUF file (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Minimum byte length of a GGUF v2/v3 header:
/// 4 (magic) + 4 (version) + 8 (tensor_count) + 8 (kv_count) = 24 bytes.
pub const GGUF_HEADER_SIZE: usize = 24;

/// Upper-bound sanity limits to reject malformed/corrupt headers.
pub const MAX_TENSOR_COUNT: u64 = 1_000_000;
pub const MAX_KV_COUNT: u64 = 1_000_000;

/// Parsed GGUF v2/v3 container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
}

/// Errors returned when parsing a GGUF header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufHeaderError {
    Truncated { expected: usize, actual: usize },
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    SanityLimitExceeded { field: &'static str, value: u64, max: u64 },
}

impl fmt::Display for GgufHeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { expected, actual } => {
                write!(f, "truncated GGUF header: expected {expected} bytes, got {actual}")
            }
            Self::BadMagic(magic) => {
                write!(f, "invalid GGUF magic bytes: {magic:?}")
            }
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version: {v} (expected 2 or 3)")
            }
            Self::SanityLimitExceeded { field, value, max } => {
                write!(f, "GGUF header {field}={value} exceeds sanity limit {max}")
            }
        }
    }
}

impl std::error::Error for GgufHeaderError {}

/// Parse a GGUF v2/v3 header from a byte slice.
pub fn parse_gguf_header(bytes: &[u8]) -> Result<GgufHeader, GgufHeaderError> {
    if bytes.len() < GGUF_HEADER_SIZE {
        return Err(GgufHeaderError::Truncated {
            expected: GGUF_HEADER_SIZE,
            actual: bytes.len(),
        });
    }

    let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
    if magic != GGUF_MAGIC {
        return Err(GgufHeaderError::BadMagic(magic));
    }

    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != 2 && version != 3 {
        return Err(GgufHeaderError::UnsupportedVersion(version));
    }

    let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(GgufHeaderError::SanityLimitExceeded {
            field: "tensor_count",
            value: tensor_count,
            max: MAX_TENSOR_COUNT,
        });
    }

    let kv_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    if kv_count > MAX_KV_COUNT {
        return Err(GgufHeaderError::SanityLimitExceeded {
            field: "kv_count",
            value: kv_count,
            max: MAX_KV_COUNT,
        });
    }

    Ok(GgufHeader {
        version,
        tensor_count,
        kv_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_header(magic: [u8; 4], version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut buf = Vec::with_capacity(GGUF_HEADER_SIZE);
        buf.extend_from_slice(&magic);
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf
    }

    #[test]
    fn parses_valid_golden_gguf_v2_and_v3() {
        let v2 = make_header(*b"GGUF", 2, 12, 34);
        assert_eq!(
            parse_gguf_header(&v2).unwrap(),
            GgufHeader {
                version: 2,
                tensor_count: 12,
                kv_count: 34,
            }
        );

        let v3 = make_header(*b"GGUF", 3, 256, 48);
        assert_eq!(
            parse_gguf_header(&v3).unwrap(),
            GgufHeader {
                version: 3,
                tensor_count: 256,
                kv_count: 48,
            }
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let bad = make_header(*b"NOPE", 3, 1, 1);
        assert_eq!(
            parse_gguf_header(&bad),
            Err(GgufHeaderError::BadMagic(*b"NOPE"))
        );
    }

    #[test]
    fn rejects_truncated_header() {
        let short = b"GGUF\x03\x00\x00\x00";
        assert_eq!(
            parse_gguf_header(short),
            Err(GgufHeaderError::Truncated {
                expected: 24,
                actual: 8,
            })
        );
    }

    #[test]
    fn rejects_unsupported_version_and_sanity_limits() {
        let v1 = make_header(*b"GGUF", 1, 1, 1);
        assert_eq!(
            parse_gguf_header(&v1),
            Err(GgufHeaderError::UnsupportedVersion(1))
        );

        let huge_tensors = make_header(*b"GGUF", 3, MAX_TENSOR_COUNT + 1, 1);
        assert!(matches!(
            parse_gguf_header(&huge_tensors),
            Err(GgufHeaderError::SanityLimitExceeded {
                field: "tensor_count",
                ..
            })
        ));
    }
}
