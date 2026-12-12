//! ATLAS-042: GGUF alignment & tensor byte-range validation.
//!
//! Computes the aligned `data_start` of a GGUF file's tensor section from
//! the header size and the file's alignment (`general.alignment`, default
//! 32), and verifies every tensor's `[start, end)` byte range fits inside
//! the file BEFORE any zero-copy views are mapped over it.
//!
//! Tensor table entries carry an `offset` relative to `data_start`. Each
//! tensor must start on an alignment boundary, its byte length is derived
//! from shape x dtype (block-quantized dtypes use their block byte widths),
//! ranges must not overlap, and every computation is checked - an
//! out-of-bounds or overflowing offset is an `Err`, never a panic, a
//! wrapped-around range, or a view onto bytes past EOF.

use std::fmt;

/// GGML dtype ids as they appear in the GGUF tensor table.
///
/// `Unknown` preserves any other raw id so unsupported types fail
/// explicitly downstream instead of being silently misinterpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    I8,
    BF16,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            8 => GgmlType::Q8_0,
            24 => GgmlType::I8,
            30 => GgmlType::BF16,
            other => GgmlType::Unknown(other),
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q8_0 => 8,
            GgmlType::I8 => 24,
            GgmlType::BF16 => 30,
            GgmlType::Unknown(id) => id,
        }
    }
}

/// One tensor-table entry as stored in a GGUF file (offset is relative to
/// the aligned `data_start` of the tensor section).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTensorInfo {
    pub name: String,
    /// Shape with dimensions as stored logically (numel is order-free).
    pub shape: Vec<u64>,
    /// GGML dtype id (0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 24=I8, 30=BF16).
    pub ggml_type: u32,
    /// Byte offset relative to `data_start`.
    pub offset: u64,
}

/// A tensor whose absolute `[start, end)` range has been validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedRange {
    pub name: String,
    pub start: u64,
    pub end: u64,
    pub nbytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorValidationError {
    ZeroAlignment,
    /// align_up overflowed u64.
    AlignmentOverflow { value: u64, alignment: u64 },
    /// GGML dtype id with no known byte width here.
    UnsupportedDType(u32),
    /// Quantized tensor whose numel is not a multiple of the block size.
    InvalidQuantizedShape { ggml_type: u32, numel: u64, block_elems: u64 },
    /// shape * dtype width (or offset addition) overflowed u64.
    Overflow { tensor: String },
    /// Tensor offset is not a multiple of the file alignment.
    MisalignedOffset { tensor: String, offset: u64, alignment: u64 },
    /// `[start, end)` runs past the end of the file.
    OutOfBounds { tensor: String, start: u64, end: u64, file_len: u64 },
    /// Two tensor ranges overlap.
    Overlapping { first: String, second: String },
    /// The aligned data section itself starts past EOF.
    HeaderOutOfBounds { data_start: u64, file_len: u64 },
}

impl fmt::Display for TensorValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorValidationError::ZeroAlignment => write!(f, "GGUF alignment must be non-zero"),
            TensorValidationError::AlignmentOverflow { value, alignment } => {
                write!(f, "aligning {value} to {alignment} overflows u64")
            }
            TensorValidationError::UnsupportedDType(t) => {
                write!(f, "unsupported GGML dtype id {t} for byte-range validation")
            }
            TensorValidationError::InvalidQuantizedShape { ggml_type, numel, block_elems } => write!(
                f, "quantized dtype {ggml_type} tensor has numel {numel}, not a multiple of block size {block_elems}"
            ),
            TensorValidationError::Overflow { tensor } => {
                write!(f, "tensor {tensor:?} byte range overflows u64")
            }
            TensorValidationError::MisalignedOffset { tensor, offset, alignment } => write!(
                f, "tensor {tensor:?} offset {offset} is not aligned to {alignment}"
            ),
            TensorValidationError::OutOfBounds { tensor, start, end, file_len } => write!(
                f, "tensor {tensor:?} range [{start}, {end}) exceeds file length {file_len}"
            ),
            TensorValidationError::Overlapping { first, second } => {
                write!(f, "tensor ranges for {first:?} and {second:?} overlap")
            }
            TensorValidationError::HeaderOutOfBounds { data_start, file_len } => write!(
                f, "aligned data_start {data_start} exceeds file length {file_len}"
            ),
        }
    }
}

impl std::error::Error for TensorValidationError {}

pub type Result<T> = std::result::Result<T, TensorValidationError>;

/// Round `value` up to the next multiple of `alignment` (checked).
pub fn align_up(value: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 {
        return Err(TensorValidationError::ZeroAlignment);
    }
    let rem = value % alignment;
    if rem == 0 {
        return Ok(value);
    }
    value
        .checked_add(alignment - rem)
        .ok_or(TensorValidationError::AlignmentOverflow { value, alignment })
}

/// The absolute byte offset where the GGUF tensor data section starts:
/// the header size rounded up to the file alignment.
pub fn compute_data_start(header_end: u64, alignment: u64) -> Result<u64> {
    align_up(header_end, alignment)
}

/// Byte length of a tensor of `shape` elements under GGML dtype `ggml_type`.
///
/// Scalar dtypes cost a fixed width per element; block-quantized Q4_0
/// (32 values / 18 bytes) and Q8_0 (32 values / 34 bytes) cost per block and
/// require numel to be a whole number of blocks.
pub fn tensor_nbytes(shape: &[u64], ggml_type: u32) -> Result<u64> {
    let mut numel: u64 = 1;
    for &dim in shape {
        numel = numel
            .checked_mul(dim)
            .ok_or(TensorValidationError::Overflow { tensor: "<shape>".into() })?;
    }
    let (block_elems, block_bytes): (u64, u64) = match ggml_type {
        0 => (1, 4),    // F32
        1 => (1, 2),    // F16
        2 => (32, 18),  // Q4_0: f16 scale + 16 nibble bytes
        8 => (32, 34),  // Q8_0: f16 scale + 32 int8
        24 => (1, 1),   // I8
        30 => (1, 2),   // BF16
        other => return Err(TensorValidationError::UnsupportedDType(other)),
    };
    if block_elems != 1 && numel % block_elems != 0 {
        return Err(TensorValidationError::InvalidQuantizedShape { ggml_type, numel, block_elems });
    }
    (numel / block_elems)
        .checked_mul(block_bytes)
        .ok_or(TensorValidationError::Overflow { tensor: "<shape>".into() })
}

/// Validate every tensor range against the file, in input order.
///
/// Rejects: zero alignment, misaligned tensor offsets, u64 overflow in any
/// size/offset computation, unsupported dtypes, quantized shapes that are
/// not whole blocks, overlapping ranges, a data section starting past EOF,
/// and any `[start, end)` running past `file_len`. Only when this returns
/// `Ok` may the caller map zero-copy views over the ranges.
pub fn validate_tensor_ranges(
    tensors: &[RawTensorInfo],
    header_end: u64,
    alignment: u64,
    file_len: u64,
) -> Result<Vec<ValidatedRange>> {
    let data_start = compute_data_start(header_end, alignment)?;
    if data_start > file_len {
        return Err(TensorValidationError::HeaderOutOfBounds { data_start, file_len });
    }

    let mut ranges: Vec<ValidatedRange> = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        if alignment != 0 && tensor.offset % alignment != 0 {
            return Err(TensorValidationError::MisalignedOffset {
                tensor: tensor.name.clone(),
                offset: tensor.offset,
                alignment,
            });
        }
        let nbytes = tensor_nbytes(&tensor.shape, tensor.ggml_type).map_err(|e| match e {
            TensorValidationError::Overflow { .. } => {
                TensorValidationError::Overflow { tensor: tensor.name.clone() }
            }
            other => other,
        })?;
        let start = data_start.checked_add(tensor.offset).ok_or_else(|| {
            TensorValidationError::Overflow { tensor: tensor.name.clone() }
        })?;
        let end = start.checked_add(nbytes).ok_or_else(|| {
            TensorValidationError::Overflow { tensor: tensor.name.clone() }
        })?;
        if end > file_len {
            return Err(TensorValidationError::OutOfBounds {
                tensor: tensor.name.clone(),
                start,
                end,
                file_len,
            });
        }
        ranges.push(ValidatedRange { name: tensor.name.clone(), start, end, nbytes });
    }

    // Overlap check on a start-sorted view (input order is preserved in the
    // returned ranges; OOB entries already failed above).
    let mut by_start: Vec<&ValidatedRange> = ranges.iter().collect();
    by_start.sort_by_key(|r| (r.start, r.end));
    for pair in by_start.windows(2) {
        let (prev, next) = (pair[0], pair[1]);
        if next.start < prev.end {
            return Err(TensorValidationError::Overlapping {
                first: prev.name.clone(),
                second: next.name.clone(),
            });
        }
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::metadata::{parse_gguf_metadata, Cursor};
    use std::path::PathBuf;

    fn raw(name: &str, shape: &[u64], ggml_type: u32, offset: u64) -> RawTensorInfo {
        RawTensorInfo { name: name.into(), shape: shape.to_vec(), ggml_type, offset }
    }

    #[test]
    fn align_up_edges_and_data_start() {
        assert_eq!(align_up(0, 32), Ok(0));
        assert_eq!(align_up(32, 32), Ok(32));
        assert_eq!(align_up(33, 32), Ok(64));
        assert_eq!(align_up(100, 32), Ok(128));
        assert_eq!(align_up(7, 1), Ok(7));
        assert_eq!(align_up(7, 0), Err(TensorValidationError::ZeroAlignment));
        assert_eq!(
            align_up(u64::MAX, 32),
            Err(TensorValidationError::AlignmentOverflow { value: u64::MAX, alignment: 32 })
        );
        assert_eq!(compute_data_start(100, 32), Ok(128));
        assert_eq!(compute_data_start(128, 32), Ok(128));
    }

    #[test]
    fn dtype_byte_widths_and_quantized_blocks() {
        assert_eq!(tensor_nbytes(&[256, 64], 0), Ok(256 * 64 * 4)); // F32
        assert_eq!(tensor_nbytes(&[64], 1), Ok(128));               // F16
        assert_eq!(tensor_nbytes(&[64], 30), Ok(128));              // BF16
        assert_eq!(tensor_nbytes(&[128], 24), Ok(128));             // I8
        assert_eq!(tensor_nbytes(&[], 0), Ok(4));                   // scalar
        assert_eq!(tensor_nbytes(&[32], 2), Ok(18));                // Q4_0 one block
        assert_eq!(tensor_nbytes(&[64], 2), Ok(36));                // Q4_0 two blocks
        assert_eq!(tensor_nbytes(&[32], 8), Ok(34));                // Q8_0 one block
        assert_eq!(tensor_nbytes(&[128, 256], 8), Ok(34 * 1024));   // Q8_0 1024 blocks
        assert_eq!(tensor_nbytes(&[33], 8),
                   Err(TensorValidationError::InvalidQuantizedShape { ggml_type: 8, numel: 33, block_elems: 32 }));
        assert_eq!(tensor_nbytes(&[64], 99), Err(TensorValidationError::UnsupportedDType(99)));
        assert_eq!(tensor_nbytes(&[u64::MAX, 2], 0),
                   Err(TensorValidationError::Overflow { tensor: "<shape>".into() }));
    }

    #[test]
    fn rejects_oob_overlap_misaligned_and_overflow_ranges() {
        let file_len = 4096u64;
        let header_end = 100u64; // data_start aligns to 128 at alignment 32
        let ok = vec![
            raw("a", &[16], 0, 0),    // [128, 192)
            raw("b", &[8], 2 - 2, 64), // F32 [192, 224)  (type 0)
            raw("c", &[32], 8, 128),  // Q8_0 [256, 290) - gap padding allowed
        ];
        let ranges = validate_tensor_ranges(&ok, header_end, 32, file_len).expect("valid ranges");
        assert_eq!(ranges.len(), 3);
        assert_eq!((ranges[0].start, ranges[0].end), (128, 192));
        assert_eq!(ranges[2].nbytes, 34);

        // Out-of-bounds offset fixture: rejected before any view could map.
        let mut oob = ok.clone();
        oob[2].offset = file_len; // start 4224 > file_len
        match validate_tensor_ranges(&oob, header_end, 32, file_len) {
            Err(TensorValidationError::OutOfBounds { tensor, .. }) => assert_eq!(tensor, "c"),
            other => panic!("expected OutOfBounds for c, got {other:?}"),
        }
        // Range that starts inside but ends past EOF.
        let mut tail = ok.clone();
        tail[0].offset = file_len - 128 - 32; // end lands 32 bytes past EOF span end==data_start+... end=file+... >file
        assert!(matches!(
            validate_tensor_ranges(&tail, header_end, 32, file_len),
            Err(TensorValidationError::OutOfBounds { .. })
        ));

        // Overlapping ranges.
        let overlap = vec![raw("a", &[64], 0, 0), raw("b", &[8], 0, 32)];
        assert!(matches!(
            validate_tensor_ranges(&overlap, header_end, 32, file_len),
            Err(TensorValidationError::Overlapping { .. })
        ));

        // Misaligned offset (16 % 32 != 0).
        let misaligned = vec![raw("a", &[4], 0, 16)];
        assert!(matches!(
            validate_tensor_ranges(&misaligned, header_end, 32, file_len),
            Err(TensorValidationError::MisalignedOffset { .. })
        ));

        // Offset addition overflow (huge aligned offset wraps past u64).
        let overflowing = vec![raw("a", &[4], 0, u64::MAX - 31)];
        assert!(validate_tensor_ranges(&overflowing, header_end, 32, file_len).is_err());

        // Zero alignment and header past EOF.
        assert_eq!(validate_tensor_ranges(&ok, header_end, 0, file_len),
                   Err(TensorValidationError::ZeroAlignment));
        assert!(matches!(
            validate_tensor_ranges(&ok, 8192, 32, file_len),
            Err(TensorValidationError::HeaderOutOfBounds { .. })
        ));
    }

    #[test]
    fn golden_gguf_tensor_ranges_validate_and_oob_is_rejected() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures/golden_llama_tiny/model_f32.gguf");
        let data = std::fs::read(&path).expect("golden GGUF fixture");
        let md = parse_gguf_metadata(&data).expect("metadata");
        let alignment = md.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32);

        let mut cursor = Cursor::new(&data);
        cursor.read_u32().unwrap(); // magic words consumed by parse; re-walk counts:
        // Simpler: header is magic(4) + version(4) + tensor_count(u64 v3) = 16 bytes.
        let tensor_count = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let mut cur = Cursor::new(&data);
        for _ in 0..16 { cur.read_u8().unwrap(); }
        for _ in 0..md.consumed { cur.read_u8().unwrap(); }

        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = cur.read_string(3).unwrap();
            let ndims = cur.read_u32().unwrap() as usize;
            let mut shape = Vec::new();
            for _ in 0..ndims { shape.push(cur.read_u64().unwrap()); }
            shape.reverse();
            let ggml_type = cur.read_u32().unwrap();
            let offset = cur.read_u64().unwrap();
            tensors.push(raw(&name, &shape, ggml_type, offset));
        }
        let header_end = cur.position() as u64;
        let _ = cursor; // silence re-walk helper above

        let ranges = validate_tensor_ranges(&tensors, header_end, alignment, data.len() as u64)
            .expect("golden tensor ranges must validate");
        assert_eq!(ranges.len(), 21);
        let data_start = align_up(header_end, alignment).unwrap();
        assert_eq!(ranges[0].start, data_start, "first tensor sits at data_start");
        for r in &ranges {
            assert!(r.end <= data.len() as u64, "{} past EOF", r.name);
            assert_eq!(r.end - r.start, r.nbytes);
        }

        // Corrupt one offset past EOF: validator must reject before mapping.
        let mut corrupt = tensors.clone();
        let last_name = {
            let last = corrupt.last_mut().unwrap();
            last.offset = (data.len() as u64) + alignment;
            last.name.clone()
        };
        match validate_tensor_ranges(&corrupt, header_end, alignment, data.len() as u64) {
            Err(TensorValidationError::OutOfBounds { tensor, .. }) => {
                assert_eq!(tensor, last_name);
            }
            other => panic!("expected OutOfBounds, got {other:?}"),
        }
    }
}
