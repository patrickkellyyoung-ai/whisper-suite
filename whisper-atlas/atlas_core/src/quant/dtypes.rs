//! GGML tensor type table: ids 0..=39 with exact block sizes and byte strides
//! (ATLAS-303).
//!
//! The ids and layouts follow llama.cpp's `enum ggml_type` and the
//! `ggml_type_traits` table (`blck_size`, `type_size`). A *block* holds
//! `block_size` logical elements in `type_size` bytes; a tensor row of `n`
//! elements therefore occupies `n / block_size * type_size` bytes and `n` must
//! be a whole number of blocks.
//!
//! Ids that llama.cpp retired (4, 5, 31, 32, 33, 36, 37, 38) are kept in the
//! table as [`Kind::Removed`] so a file that still names them is rejected with
//! a precise error instead of being misread as something else.

use std::fmt;

/// K-quant super-block size (`QK_K`).
pub const QK_K: u32 = 256;
/// Highest GGML type id covered by this table.
pub const MAX_TYPE_ID: u32 = 39;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Float,
    Int,
    /// Legacy 32-element-block quantizations (Q4_0 .. Q8_1, IQ4_NL, MXFP4).
    Legacy,
    /// K-quants over 256-element super-blocks (Q2_K .. Q8_K).
    KQuant,
    /// Importance-matrix quants (IQ1_S .. IQ4_XS).
    IQuant,
    /// Ternary (TQ1_0, TQ2_0).
    Ternary,
    /// Retired id: never valid in a file.
    Removed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlType {
    pub id: u32,
    pub name: &'static str,
    /// Logical elements per block.
    pub block_size: u32,
    /// Bytes per block (0 for removed ids).
    pub type_size: u32,
    pub kind: Kind,
}

impl GgmlType {
    pub fn is_quantized(&self) -> bool {
        matches!(self.kind, Kind::Legacy | Kind::KQuant | Kind::IQuant | Kind::Ternary)
    }

    /// Storage bits per logical element (e.g. Q4_0 = 4.5, Q6_K = 6.5625).
    pub fn bits_per_weight(&self) -> f64 {
        if self.block_size == 0 {
            return 0.0;
        }
        f64::from(self.type_size) * 8.0 / f64::from(self.block_size)
    }

    /// Bytes for one row of `n` elements. `n` must be a whole number of blocks.
    pub fn row_size(&self, n: u64) -> Result<u64, DTypeError> {
        if self.kind == Kind::Removed {
            return Err(DTypeError::Removed(self.id));
        }
        let b = u64::from(self.block_size);
        if n % b != 0 {
            return Err(DTypeError::NotBlockAligned { id: self.id, n, block_size: self.block_size });
        }
        (n / b).checked_mul(u64::from(self.type_size)).ok_or(DTypeError::Overflow)
    }

    /// Bytes for a tensor of `shape` (row-major; the first dimension is the
    /// contiguous row, as in GGUF). Empty shapes are scalars of one element.
    pub fn tensor_size(&self, shape: &[u64]) -> Result<u64, DTypeError> {
        let (row, rows) = match shape.split_first() {
            Some((&r, rest)) => (r, rest),
            None => (1, &[][..]),
        };
        let mut total = self.row_size(row)?;
        for &d in rows {
            total = total.checked_mul(d).ok_or(DTypeError::Overflow)?;
        }
        Ok(total)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DTypeError {
    /// Id beyond the table (> 39).
    Unknown(u32),
    /// Id that llama.cpp retired.
    Removed(u32),
    UnknownName(String),
    NotBlockAligned { id: u32, n: u64, block_size: u32 },
    Overflow,
}

impl fmt::Display for DTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(id) => write!(f, "unknown GGML type id {id} (table covers 0..={MAX_TYPE_ID})"),
            Self::Removed(id) => write!(f, "GGML type id {id} was removed from llama.cpp and is not valid"),
            Self::UnknownName(n) => write!(f, "unknown GGML type name {n:?}"),
            Self::NotBlockAligned { id, n, block_size } => {
                write!(f, "row of {n} elements is not a multiple of block size {block_size} for GGML type {id}")
            }
            Self::Overflow => write!(f, "tensor byte size overflows u64"),
        }
    }
}

impl std::error::Error for DTypeError {}

const fn t(id: u32, name: &'static str, block_size: u32, type_size: u32, kind: Kind) -> GgmlType {
    GgmlType { id, name, block_size, type_size, kind }
}

const fn removed(id: u32, name: &'static str) -> GgmlType {
    GgmlType { id, name, block_size: 1, type_size: 0, kind: Kind::Removed }
}

/// Index == GGML type id.
pub const GGML_TYPES: [GgmlType; 40] = [
    t(0, "F32", 1, 4, Kind::Float),
    t(1, "F16", 1, 2, Kind::Float),
    t(2, "Q4_0", 32, 18, Kind::Legacy),
    t(3, "Q4_1", 32, 20, Kind::Legacy),
    removed(4, "Q4_2"),
    removed(5, "Q4_3"),
    t(6, "Q5_0", 32, 22, Kind::Legacy),
    t(7, "Q5_1", 32, 24, Kind::Legacy),
    t(8, "Q8_0", 32, 34, Kind::Legacy),
    t(9, "Q8_1", 32, 36, Kind::Legacy),
    t(10, "Q2_K", QK_K, 84, Kind::KQuant),
    t(11, "Q3_K", QK_K, 110, Kind::KQuant),
    t(12, "Q4_K", QK_K, 144, Kind::KQuant),
    t(13, "Q5_K", QK_K, 176, Kind::KQuant),
    t(14, "Q6_K", QK_K, 210, Kind::KQuant),
    t(15, "Q8_K", QK_K, 292, Kind::KQuant),
    t(16, "IQ2_XXS", QK_K, 66, Kind::IQuant),
    t(17, "IQ2_XS", QK_K, 74, Kind::IQuant),
    t(18, "IQ3_XXS", QK_K, 98, Kind::IQuant),
    t(19, "IQ1_S", QK_K, 50, Kind::IQuant),
    t(20, "IQ4_NL", 32, 18, Kind::IQuant),
    t(21, "IQ3_S", QK_K, 110, Kind::IQuant),
    t(22, "IQ2_S", QK_K, 82, Kind::IQuant),
    t(23, "IQ4_XS", QK_K, 136, Kind::IQuant),
    t(24, "I8", 1, 1, Kind::Int),
    t(25, "I16", 1, 2, Kind::Int),
    t(26, "I32", 1, 4, Kind::Int),
    t(27, "I64", 1, 8, Kind::Int),
    t(28, "F64", 1, 8, Kind::Float),
    t(29, "IQ1_M", QK_K, 56, Kind::IQuant),
    t(30, "BF16", 1, 2, Kind::Float),
    removed(31, "Q4_0_4_4"),
    removed(32, "Q4_0_4_8"),
    removed(33, "Q4_0_8_8"),
    t(34, "TQ1_0", QK_K, 54, Kind::Ternary),
    t(35, "TQ2_0", QK_K, 66, Kind::Ternary),
    removed(36, "IQ4_NL_4_4"),
    removed(37, "IQ4_NL_4_8"),
    removed(38, "IQ4_NL_8_8"),
    t(39, "MXFP4", 32, 17, Kind::Legacy),
];

/// Look up a type by raw GGML id. Retired ids and ids past the table are errors.
pub fn by_id(id: u32) -> Result<&'static GgmlType, DTypeError> {
    let entry = GGML_TYPES.get(id as usize).ok_or(DTypeError::Unknown(id))?;
    if entry.kind == Kind::Removed {
        return Err(DTypeError::Removed(id));
    }
    Ok(entry)
}

/// Look up a type by (case-insensitive) name, e.g. `"q4_k"`.
pub fn by_name(name: &str) -> Result<&'static GgmlType, DTypeError> {
    GGML_TYPES
        .iter()
        .find(|e| e.kind != Kind::Removed && e.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| DTypeError::UnknownName(name.to_string()))
}

/// All valid (non-retired) types in id order.
pub fn valid_types() -> impl Iterator<Item = &'static GgmlType> {
    GGML_TYPES.iter().filter(|e| e.kind != Kind::Removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent derivation: each block's byte count from its llama.cpp
    /// struct members, NOT from the table above.
    /// (id, [(member, bytes), ...])
    fn layout(id: u32) -> Option<Vec<(&'static str, u32)>> {
        let h = 2; // ggml_half
        Some(match id {
            0 => vec![("float", 4)],
            1 => vec![("half", h)],
            2 => vec![("d", h), ("qs[16]", 16)],
            3 => vec![("d", h), ("m", h), ("qs[16]", 16)],
            6 => vec![("d", h), ("qh[4]", 4), ("qs[16]", 16)],
            7 => vec![("d", h), ("m", h), ("qh[4]", 4), ("qs[16]", 16)],
            8 => vec![("d", h), ("qs[32]", 32)],
            9 => vec![("d", h), ("s", h), ("qs[32]", 32)],
            10 => vec![("scales[16]", 16), ("qs[64]", 64), ("d", h), ("dmin", h)],
            11 => vec![("hmask[32]", 32), ("qs[64]", 64), ("scales[12]", 12), ("d", h)],
            12 => vec![("d", h), ("dmin", h), ("scales[12]", 12), ("qs[128]", 128)],
            13 => vec![("d", h), ("dmin", h), ("scales[12]", 12), ("qh[32]", 32), ("qs[128]", 128)],
            14 => vec![("ql[128]", 128), ("qh[64]", 64), ("scales[16]", 16), ("d", h)],
            15 => vec![("d(float)", 4), ("qs[256]", 256), ("bsums[16] i16", 32)],
            16 => vec![("d", h), ("qs[32] u16", 64)],
            17 => vec![("d", h), ("qs[32] u16", 64), ("scales[8]", 8)],
            18 => vec![("d", h), ("qs[3*256/8]", 96)],
            19 => vec![("d", h), ("qs[32]", 32), ("qh[8] u16", 16)],
            20 => vec![("d", h), ("qs[16]", 16)],
            21 => vec![("d", h), ("qs[64]", 64), ("qh[8]", 8), ("signs[32]", 32), ("scales[4]", 4)],
            22 => vec![("d", h), ("qs[64]", 64), ("qh[8]", 8), ("scales[8]", 8)],
            23 => vec![("d", h), ("scales_h", h), ("scales_l[4]", 4), ("qs[128]", 128)],
            24 => vec![("int8", 1)],
            25 => vec![("int16", 2)],
            26 => vec![("int32", 4)],
            27 => vec![("int64", 8)],
            28 => vec![("double", 8)],
            29 => vec![("qs[32]", 32), ("qh[16]", 16), ("scales[8]", 8)],
            30 => vec![("bf16", 2)],
            34 => vec![("qs[48]", 48), ("qh[4]", 4), ("d", h)],
            35 => vec![("qs[64]", 64), ("d", h)],
            39 => vec![("e", 1), ("qs[16]", 16)],
            _ => return None,
        })
    }

    #[test]
    fn table_index_equals_id_and_covers_0_to_39() {
        assert_eq!(GGML_TYPES.len() as u32, MAX_TYPE_ID + 1);
        for (i, e) in GGML_TYPES.iter().enumerate() {
            assert_eq!(e.id as usize, i, "{}", e.name);
        }
    }

    #[test]
    fn every_block_size_and_byte_stride_matches_struct_layout() {
        let mut checked = 0;
        for e in GGML_TYPES.iter().filter(|e| e.kind != Kind::Removed) {
            let parts = layout(e.id).unwrap_or_else(|| panic!("no layout for {}", e.name));
            let bytes: u32 = parts.iter().map(|(_, b)| *b).sum();
            assert_eq!(e.type_size, bytes, "{} (id {}) stride: table {} vs layout {:?}", e.name, e.id, e.type_size, parts);
            checked += 1;
        }
        assert_eq!(checked, 32, "32 valid types");
    }

    #[test]
    fn block_sizes_are_scalar_32_or_256() {
        for e in valid_types() {
            let ok = match e.kind {
                Kind::Float | Kind::Int => e.block_size == 1,
                Kind::Legacy => e.block_size == 32,
                Kind::KQuant | Kind::Ternary => e.block_size == 256,
                Kind::IQuant => e.block_size == 256 || (e.name == "IQ4_NL" && e.block_size == 32),
                Kind::Removed => unreachable!(),
            };
            assert!(ok, "{} block_size {}", e.name, e.block_size);
        }
    }

    #[test]
    fn bits_per_weight_match_published_llama_cpp_values() {
        let want: &[(&str, f64)] = &[
            ("F32", 32.0), ("F16", 16.0), ("BF16", 16.0), ("F64", 64.0),
            ("Q4_0", 4.5), ("Q4_1", 5.0), ("Q5_0", 5.5), ("Q5_1", 6.0), ("Q8_0", 8.5), ("Q8_1", 9.0),
            ("Q2_K", 2.625), ("Q3_K", 3.4375), ("Q4_K", 4.5), ("Q5_K", 5.5), ("Q6_K", 6.5625), ("Q8_K", 9.125),
            ("IQ2_XXS", 2.0625), ("IQ2_XS", 2.3125), ("IQ2_S", 2.5625), ("IQ3_XXS", 3.0625), ("IQ3_S", 3.4375),
            ("IQ1_S", 1.5625), ("IQ1_M", 1.75), ("IQ4_NL", 4.5), ("IQ4_XS", 4.25),
            ("TQ1_0", 1.6875), ("TQ2_0", 2.0625), ("MXFP4", 4.25),
        ];
        for (name, bpw) in want {
            let e = by_name(name).unwrap();
            assert!((e.bits_per_weight() - bpw).abs() < 1e-12, "{name}: {} vs {bpw}", e.bits_per_weight());
        }
    }

    #[test]
    fn well_known_ids_and_names() {
        let pairs: &[(u32, &str)] = &[
            (0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"), (8, "Q8_0"), (9, "Q8_1"),
            (10, "Q2_K"), (11, "Q3_K"), (12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"), (15, "Q8_K"),
            (16, "IQ2_XXS"), (17, "IQ2_XS"), (18, "IQ3_XXS"), (19, "IQ1_S"), (20, "IQ4_NL"), (21, "IQ3_S"),
            (22, "IQ2_S"), (23, "IQ4_XS"), (24, "I8"), (25, "I16"), (26, "I32"), (27, "I64"), (28, "F64"),
            (29, "IQ1_M"), (30, "BF16"), (34, "TQ1_0"), (35, "TQ2_0"), (39, "MXFP4"),
        ];
        for (id, name) in pairs {
            assert_eq!(by_id(*id).unwrap().name, *name);
            assert_eq!(by_name(name).unwrap().id, *id);
        }
        assert_eq!(by_name("q4_k").unwrap().id, 12);
        assert_eq!(by_name("Iq4_Xs").unwrap().id, 23);
    }

    #[test]
    fn names_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for e in GGML_TYPES.iter() {
            assert!(seen.insert(e.name), "duplicate name {}", e.name);
        }
    }

    #[test]
    fn removed_and_unknown_ids_are_rejected_explicitly() {
        for id in [4u32, 5, 31, 32, 33, 36, 37, 38] {
            assert_eq!(by_id(id), Err(DTypeError::Removed(id)));
        }
        assert_eq!(by_id(40), Err(DTypeError::Unknown(40)));
        assert_eq!(by_id(u32::MAX), Err(DTypeError::Unknown(u32::MAX)));
        assert_eq!(by_name("Q4_2"), Err(DTypeError::UnknownName("Q4_2".into())));
        assert_eq!(by_name(""), Err(DTypeError::UnknownName(String::new())));
        assert_eq!(valid_types().count(), 32);
    }

    #[test]
    fn row_and_tensor_sizes() {
        let q4k = by_name("Q4_K").unwrap();
        assert_eq!(q4k.row_size(256).unwrap(), 144);
        assert_eq!(q4k.row_size(4096).unwrap(), 16 * 144);
        assert_eq!(q4k.row_size(0).unwrap(), 0);
        assert_eq!(q4k.tensor_size(&[4096, 4096]).unwrap(), 4096 * 16 * 144);
        let q4_0 = by_name("Q4_0").unwrap();
        assert_eq!(q4_0.tensor_size(&[64, 3]).unwrap(), 3 * 2 * 18);
        assert_eq!(by_name("F32").unwrap().tensor_size(&[]).unwrap(), 4);
        assert_eq!(by_name("F16").unwrap().tensor_size(&[7, 5, 3]).unwrap(), 7 * 5 * 3 * 2);
        assert_eq!(
            q4k.row_size(255),
            Err(DTypeError::NotBlockAligned { id: 12, n: 255, block_size: 256 })
        );
        assert!(q4_0.row_size(33).is_err());
        assert_eq!(q4k.tensor_size(&[256, u64::MAX]), Err(DTypeError::Overflow));
        assert_eq!(by_name("F64").unwrap().row_size(u64::MAX), Err(DTypeError::Overflow));
        // A retired entry reached through the raw table still cannot size a tensor.
        assert_eq!(GGML_TYPES[4].row_size(32), Err(DTypeError::Removed(4)));
    }

    #[test]
    fn classification_is_consistent() {
        assert!(by_name("Q6_K").unwrap().is_quantized());
        assert!(by_name("IQ1_S").unwrap().is_quantized());
        assert!(by_name("TQ2_0").unwrap().is_quantized());
        assert!(by_name("MXFP4").unwrap().is_quantized());
        for n in ["F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64"] {
            assert!(!by_name(n).unwrap().is_quantized(), "{n}");
        }
        assert_eq!(valid_types().filter(|e| e.kind == Kind::KQuant).count(), 6);
        assert_eq!(valid_types().filter(|e| e.kind == Kind::IQuant).count(), 9);
    }

    #[test]
    fn agrees_with_existing_gguf_descriptors() {
        use crate::gguf::quant::DTYPE_DESCRIPTORS;
        for d in DTYPE_DESCRIPTORS.iter() {
            let e = by_id(d.type_id).unwrap();
            assert_eq!(e.name, d.name);
            assert_eq!(e.block_size, d.block_size, "{}", d.name);
            assert_eq!(e.type_size, d.byte_width, "{}", d.name);
        }
    }
}
