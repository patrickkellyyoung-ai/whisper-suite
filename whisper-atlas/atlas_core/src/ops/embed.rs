//! ATLAS-109: bounds-checked token embedding lookup over mapped weights.
//!
//! Reads one embedding row directly out of a mapped weight byte slice -
//! no whole-matrix copy, and only the requested row is decoded:
//!
//! * `F32`: row bytes reinterpreted as little-endian f32 values.
//! * `F16`: row bytes decoded half-precision -> f32.
//! * `Q8_0`: per-32-value blocks (f16 scale + 32 int8) dequantized to f32.
//!
//! Every lookup validates the token id, the hidden dimension, and the
//! byte length of the mapped slice BEFORE slicing, returning structured
//! [`EmbedError`]s (out-of-range token IDs included) instead of panicking.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedDtype {
    F32,
    F16,
    Q8_0,
}

impl EmbedDtype {
    /// Bytes per row for a given hidden size under this dtype.
    pub fn row_bytes(self, hidden: usize) -> Option<usize> {
        match self {
            EmbedDtype::F32 => hidden.checked_mul(4),
            EmbedDtype::F16 => hidden.checked_mul(2),
            EmbedDtype::Q8_0 => {
                if hidden % 32 != 0 {
                    return None;
                }
                (hidden / 32).checked_mul(34)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedError {
    /// Token id at or beyond the vocabulary size.
    TokenOutOfRange { token: u32, vocab: usize },
    /// hidden == 0, or not a multiple of 32 for Q8_0.
    InvalidHiddenDim { hidden: usize, dtype: EmbedDtype },
    /// Mapped slice shorter than the full embedding table (or the row).
    Truncated { needed: usize, actual: usize },
    /// vocab * row_bytes overflowed usize.
    SizeOverflow,
}

impl fmt::Display for EmbedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmbedError::TokenOutOfRange { token, vocab } => {
                write!(f, "token id {token} out of range for vocabulary of {vocab}")
            }
            EmbedError::InvalidHiddenDim { hidden, dtype } => {
                write!(f, "invalid hidden dim {hidden} for embedding dtype {dtype:?}")
            }
            EmbedError::Truncated { needed, actual } => {
                write!(f, "embedding weights truncated: need {needed} bytes, have {actual}")
            }
            EmbedError::SizeOverflow => write!(f, "embedding table size overflows usize"),
        }
    }
}

impl std::error::Error for EmbedError {}

pub type Result<T> = std::result::Result<T, EmbedError>;

/// Decode one IEEE 754 half-precision bit pattern to f32 (exact for all
/// normal/subnormal finite values; infinities and NaNs preserve class).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = f64::from(h & 0x3ff);
    let value = match exp {
        0 => frac * f64::exp2(-24.0),                    // subnormal (or zero)
        31 => {
            if frac == 0.0 { f64::INFINITY } else { f64::NAN }
        }
        _ => (1.0 + frac / 1024.0) * f64::exp2(f64::from(exp - 15)),
    };
    (sign * value) as f32
}

fn row_slice<'a>(
    weights: &'a [u8],
    vocab: usize,
    hidden: usize,
    token: u32,
    dtype: EmbedDtype,
) -> Result<&'a [u8]> {
    if hidden == 0 || (dtype == EmbedDtype::Q8_0 && hidden % 32 != 0) {
        return Err(EmbedError::InvalidHiddenDim { hidden, dtype });
    }
    if token as usize >= vocab {
        return Err(EmbedError::TokenOutOfRange { token, vocab });
    }
    let row_bytes = dtype
        .row_bytes(hidden)
        .ok_or(EmbedError::SizeOverflow)?;
    let table_bytes = vocab
        .checked_mul(row_bytes)
        .ok_or(EmbedError::SizeOverflow)?;
    if weights.len() < table_bytes {
        return Err(EmbedError::Truncated { needed: table_bytes, actual: weights.len() });
    }
    let start = token as usize * row_bytes;
    Ok(&weights[start..start + row_bytes])
}

/// Zero-copy view of one raw embedding row inside the mapped weights
/// (valid for every dtype; decode with [`lookup`] for f32 values).
pub fn embedding_row_bytes<'a>(
    weights: &'a [u8],
    vocab: usize,
    hidden: usize,
    token: u32,
    dtype: EmbedDtype,
) -> Result<&'a [u8]> {
    row_slice(weights, vocab, hidden, token, dtype)
}

/// Look up and decode one embedding row as f32 values.
pub fn lookup(
    weights: &[u8],
    vocab: usize,
    hidden: usize,
    token: u32,
    dtype: EmbedDtype,
) -> Result<Vec<f32>> {
    let row = row_slice(weights, vocab, hidden, token, dtype)?;
    Ok(match dtype {
        EmbedDtype::F32 => row
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        EmbedDtype::F16 => row
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        EmbedDtype::Q8_0 => {
            let mut out = Vec::with_capacity(hidden);
            for block in row.chunks_exact(34) {
                let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for &raw in &block[2..34] {
                    out.push(scale * f32::from(raw as i8));
                }
            }
            out
        }
    })
}

/// Look up several token rows (in the given order) as f32 values.
/// Fails on the first out-of-range token.
pub fn lookup_many(
    weights: &[u8],
    vocab: usize,
    hidden: usize,
    tokens: &[u32],
    dtype: EmbedDtype,
) -> Result<Vec<Vec<f32>>> {
    tokens.iter().map(|&t| lookup(weights, vocab, hidden, t, dtype)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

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
    fn f32_lookup_rows_and_bounds() {
        let table = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        close(&lookup(&table, 4, 3, 0, EmbedDtype::F32).unwrap(), &[1.0, 2.0, 3.0], 0.0, "tok0");
        close(&lookup(&table, 4, 3, 2, EmbedDtype::F32).unwrap(), &[7.0, 8.0, 9.0], 0.0, "tok2");
        close(&lookup(&table, 4, 3, 3, EmbedDtype::F32).unwrap(), &[10.0, 11.0, 12.0], 0.0, "tok3");
        // Zero-copy row view points at exactly token 2's bytes.
        let row = embedding_row_bytes(&table, 4, 3, 2, EmbedDtype::F32).unwrap();
        assert_eq!(row, &table[24..36]);
        // Batch lookup preserves order and repeats.
        let rows = lookup_many(&table, 4, 3, &[3, 0, 3], EmbedDtype::F32).unwrap();
        assert_eq!(rows[0], rows[2]);
        close(&rows[1], &[1.0, 2.0, 3.0], 0.0, "batch tok0");
    }

    #[test]
    fn f16_lookup_decodes_halves() {
        // Known half bit patterns: 1.0=0x3C00, -2.0=0xC000, 0.5=0x3800,
        // 0.0=0x0000, -0.0=0x8000, smallest subnormal 0x0001, inf 0x7C00.
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xC000), -2.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert!((f16_bits_to_f32(0x0001) - 5.9604645e-8).abs() < 1e-12);
        assert_eq!(f16_bits_to_f32(0x7C00), f32::INFINITY);
        assert!(f16_bits_to_f32(0x7E00).is_nan());

        let mut table = Vec::new();
        for bits in [0x3C00u16, 0xC000, 0x3800, 0x4000] {
            table.extend_from_slice(&bits.to_le_bytes());
        }
        let got = lookup(&table, 1, 4, 0, EmbedDtype::F16).unwrap();
        close(&got, &[1.0, -2.0, 0.5, 2.0], 0.0, "f16 row");
    }

    #[test]
    fn q8_lookup_dequantizes_blocks() {
        // hidden=64: block0 scale 0.5 (0x3800), block1 scale -0.25 (0xB800? compute: -0.25 half = 0xB400)
        // -0.25: sign 1, exp 14 (01110), frac 0 -> 1 01110 0000000000 = 0xB400.
        let mut table = Vec::new();
        table.extend_from_slice(&0x3800u16.to_le_bytes());
        table.extend_from_slice(&[4i8; 32].map(|v| v as u8));
        table.extend_from_slice(&0xB400u16.to_le_bytes());
        table.extend_from_slice(&[8i8; 32].map(|v| v as u8));
        let got = lookup(&table, 1, 64, 0, EmbedDtype::Q8_0).unwrap();
        assert_eq!(got.len(), 64);
        assert!(got[..32].iter().all(|v| *v == 2.0), "block0: {:?}", &got[..4]);
        assert!(got[32..].iter().all(|v| *v == -2.0), "block1: {:?}", &got[32..36]);

        // Non-multiple-of-32 hidden dim is a structured error.
        assert_eq!(lookup(&table, 1, 33, 0, EmbedDtype::Q8_0),
                   Err(EmbedError::InvalidHiddenDim { hidden: 33, dtype: EmbedDtype::Q8_0 }));
    }

    #[test]
    fn structured_errors_for_oob_truncated_and_bad_shape() {
        let table = f32_bytes(&[0.0; 12]); // vocab 4 x hidden 3
        assert_eq!(lookup(&table, 4, 3, 4, EmbedDtype::F32),
                   Err(EmbedError::TokenOutOfRange { token: 4, vocab: 4 }));
        assert_eq!(lookup(&table, 4, 3, u32::MAX, EmbedDtype::F32),
                   Err(EmbedError::TokenOutOfRange { token: u32::MAX, vocab: 4 }));
        // Batch fails on the bad token without partial success.
        assert!(lookup_many(&table, 4, 3, &[0, 99], EmbedDtype::F32).is_err());
        // Truncated mapped slice.
        assert_eq!(lookup(&table[..20], 4, 3, 0, EmbedDtype::F32),
                   Err(EmbedError::Truncated { needed: 48, actual: 20 }));
        // Zero hidden dim.
        assert!(matches!(lookup(&table, 4, 0, 0, EmbedDtype::F32),
                         Err(EmbedError::InvalidHiddenDim { hidden: 0, .. })));
        // Overflowing table size.
        assert!(matches!(lookup(&table, usize::MAX, 3, 0, EmbedDtype::F32),
                         Err(EmbedError::SizeOverflow)));
    }

    #[test]
    fn golden_single_safetensors_embed_tokens() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures/golden_llama_tiny/single_safetensors/model.safetensors");
        let data = std::fs::read(&path).expect("golden safetensors fixture");
        let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let header = String::from_utf8_lossy(&data[8..8 + hlen]).into_owned();
        let at = header.find("\"model.embed_tokens.weight\"").expect("embed tensor in header");
        let rest = &header[at..];
        let off_at = rest.find("\"data_offsets\"").expect("data_offsets");
        let nums: Vec<usize> = rest[off_at..]
            .trim_start_matches(|c: char| !(c == '[' || c.is_ascii_digit()))
            .trim_start_matches('[')
            .split(|c: char| !(c.is_ascii_digit()))
            .take(2)
            .map(|s| s.parse().unwrap())
            .collect();
        let (start, end) = (nums[0], nums[1]);
        let table = &data[8 + hlen + start..8 + hlen + end];
        assert_eq!(table.len(), 256 * 64 * 4, "vocab 256 x hidden 64 f32");

        let row7 = lookup(table, 256, 64, 7, EmbedDtype::F32).unwrap();
        let expect: Vec<f32> = (0..64)
            .map(|i| {
                let s = 7 * 64 * 4 + i * 4;
                f32::from_le_bytes(table[s..s + 4].try_into().unwrap())
            })
            .collect();
        close(&row7, &expect, 0.0, "golden token 7");
        assert!(row7.iter().all(|v| v.is_finite()));
        assert_eq!(lookup(table, 256, 64, 256, EmbedDtype::F32),
                   Err(EmbedError::TokenOutOfRange { token: 256, vocab: 256 }));
    }
}
