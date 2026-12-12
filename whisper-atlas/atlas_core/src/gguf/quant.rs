//! GGML dtype storage descriptors for GGUF tensors.
//!
//! `block_size` is the number of logical elements represented by one storage
//! block and `byte_width` is the number of bytes in that block. Scalar formats
//! use a block size of one; quantized formats use their native GGML block sizes.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DTypeDescriptor {
    pub type_id: u32,
    pub name: &'static str,
    pub block_size: u32,
    pub byte_width: u32,
    pub supported: bool,
}

impl DTypeDescriptor {
    /// Number of storage bytes needed for `elements`, rounded up to a whole
    /// storage block. Returns `None` if arithmetic would overflow.
    pub fn storage_bytes(self, elements: u64) -> Option<u64> {
        if elements == 0 {
            return Some(0);
        }
        let block = u64::from(self.block_size);
        let width = u64::from(self.byte_width);
        let blocks = elements.checked_add(block - 1)?.checked_div(block)?;
        blocks.checked_mul(width)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantError {
    UnsupportedDType(u32),
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedDType(id) => write!(f, "unsupported GGML dtype {id}"),
        }
    }
}

impl std::error::Error for QuantError {}

/// The GGML dtypes currently supported by the ATLAS zero-copy reader.
pub const DTYPE_DESCRIPTORS: [DTypeDescriptor; 6] = [
    DTypeDescriptor { type_id: 0, name: "F32", block_size: 1, byte_width: 4, supported: true },
    DTypeDescriptor { type_id: 1, name: "F16", block_size: 1, byte_width: 2, supported: true },
    DTypeDescriptor { type_id: 30, name: "BF16", block_size: 1, byte_width: 2, supported: true },
    DTypeDescriptor { type_id: 8, name: "Q8_0", block_size: 32, byte_width: 34, supported: true },
    DTypeDescriptor { type_id: 2, name: "Q4_0", block_size: 32, byte_width: 18, supported: true },
    DTypeDescriptor { type_id: 24, name: "I8", block_size: 1, byte_width: 1, supported: true },
];

/// Look up a descriptor directly from the raw GGML type ID in a GGUF file.
pub fn descriptor_for_id(type_id: u32) -> Result<&'static DTypeDescriptor, QuantError> {
    DTYPE_DESCRIPTORS
        .iter()
        .find(|entry| entry.type_id == type_id && entry.supported)
        .ok_or(QuantError::UnsupportedDType(type_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_cover_supported_scalar_and_quantized_formats() {
        let expected = [
            (0, 1, 4),
            (1, 1, 2),
            (30, 1, 2),
            (8, 32, 34),
            (2, 32, 18),
            (24, 1, 1),
        ];
        for (type_id, block_size, byte_width) in expected {
            let entry = descriptor_for_id(type_id).expect("dtype should be supported");
            assert!(entry.supported);
            assert_eq!(entry.block_size, block_size);
            assert_eq!(entry.byte_width, byte_width);
        }
    }

    #[test]
    fn storage_size_rounds_quantized_tensors_to_full_blocks() {
        let q4 = descriptor_for_id(2).unwrap();
        assert_eq!(q4.storage_bytes(0), Some(0));
        assert_eq!(q4.storage_bytes(1), Some(18));
        assert_eq!(q4.storage_bytes(32), Some(18));
        assert_eq!(q4.storage_bytes(33), Some(36));
        assert_eq!(descriptor_for_id(0).unwrap().storage_bytes(3), Some(12));
    }

    #[test]
    fn unknown_ggml_type_returns_explicit_unsupported_error() {
        assert_eq!(
            descriptor_for_id(999),
            Err(QuantError::UnsupportedDType(999))
        );
    }
}
