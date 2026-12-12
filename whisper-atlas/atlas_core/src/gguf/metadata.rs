//! ATLAS-040: GGUF metadata key/value decoder.
//!
//! Decodes all 13 GGUF value types (ids 0..=12):
//! UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY,
//! UINT64, INT64, FLOAT64 - including nested arrays (an ARRAY whose element
//! type is itself ARRAY, and string/int/float arrays).
//!
//! Wire format (GGUF v2/v3): each entry is a key string, a little-endian
//! `u32` value-type id, then the value. Strings and array lengths are `u32`
//! in v2 and `u64` in v3. Arrays are `u32 elem_type` + length + the elements
//! back-to-back with no per-element type ids.
//!
//! Every read is bounds-checked before allocation: truncated buffers,
//! absurd string/array lengths, invalid UTF-8, unknown type ids, non-0/1
//! bools, and over-deep nesting all return [`GgufMetadataError`] instead of
//! panicking or allocating unbounded memory.

use std::fmt;

/// GGUF v2 length prefix width (strings, array lengths, kv/tensor counts).
pub const GGUF_V2: u32 = 2;
/// GGUF v3 length prefix width.
pub const GGUF_V3: u32 = 3;

/// Maximum ARRAY nesting depth accepted (guards against cyclic-ish payloads).
pub const MAX_ARRAY_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    /// The GGUF wire type id (0..=12) this value decodes from.
    pub fn type_id(&self) -> u32 {
        match self {
            GgufValue::UInt8(_) => 0,
            GgufValue::Int8(_) => 1,
            GgufValue::UInt16(_) => 2,
            GgufValue::Int16(_) => 3,
            GgufValue::UInt32(_) => 4,
            GgufValue::Int32(_) => 5,
            GgufValue::Float32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::String(_) => 8,
            GgufValue::Array(_) => 9,
            GgufValue::UInt64(_) => 10,
            GgufValue::Int64(_) => 11,
            GgufValue::Float64(_) => 12,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::UInt8(v) => Some(u64::from(*v)),
            GgufValue::UInt16(v) => Some(u64::from(*v)),
            GgufValue::UInt32(v) => Some(u64::from(*v)),
            GgufValue::UInt64(v) => Some(*v),
            GgufValue::Int8(v) => Some(*v as u64),
            GgufValue::Int16(v) => Some(*v as u64),
            GgufValue::Int32(v) => Some(*v as u64),
            GgufValue::Int64(v) => Some(*v as u64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufMetadataError {
    /// Read ran past the end of the buffer.
    Truncated { offset: usize, needed: usize, available: usize },
    /// String bytes were not valid UTF-8.
    InvalidUtf8 { offset: usize },
    /// Value type id outside 0..=12.
    UnknownType(u32),
    /// BOOL byte other than 0 or 1.
    InvalidBool(u8),
    /// Length/count does not fit usize or exceeds remaining input.
    LengthOverflow { what: &'static str, length: u64 },
    /// ARRAY nesting beyond MAX_ARRAY_DEPTH.
    NestingTooDeep,
    /// GGUF magic bytes were not "GGUF".
    BadMagic,
    /// Unsupported GGUF version (only 2 and 3 are decodable here).
    UnsupportedVersion(u32),
}

impl fmt::Display for GgufMetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufMetadataError::Truncated { offset, needed, available } => write!(
                f, "truncated GGUF metadata at offset {offset}: need {needed} bytes, {available} left"
            ),
            GgufMetadataError::InvalidUtf8 { offset } => {
                write!(f, "invalid UTF-8 in GGUF string at offset {offset}")
            }
            GgufMetadataError::UnknownType(id) => write!(f, "unknown GGUF value type id {id}"),
            GgufMetadataError::InvalidBool(b) => write!(f, "invalid GGUF bool byte {b} (want 0 or 1)"),
            GgufMetadataError::LengthOverflow { what, length } => {
                write!(f, "GGUF {what} length {length} exceeds remaining input")
            }
            GgufMetadataError::NestingTooDeep => {
                write!(f, "GGUF array nesting deeper than {MAX_ARRAY_DEPTH}")
            }
            GgufMetadataError::BadMagic => write!(f, "bad GGUF magic (expected \"GGUF\")"),
            GgufMetadataError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
        }
    }
}

impl std::error::Error for GgufMetadataError {}

pub type Result<T> = std::result::Result<T, GgufMetadataError>;

/// Bounds-checked little-endian cursor over a byte slice.
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Cursor { data, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let available = self.remaining();
        if n > available {
            return Err(GgufMetadataError::Truncated { offset: self.pos, needed: n, available });
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    pub fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    pub fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    pub fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    /// Version-dependent length: u32 for GGUF v2, u64 for v3.
    pub fn read_length(&mut self, version: u32) -> Result<u64> {
        match version {
            GGUF_V2 => Ok(u64::from(self.read_u32()?)),
            GGUF_V3 => self.read_u64(),
            other => Err(GgufMetadataError::UnsupportedVersion(other)),
        }
    }

    /// Length-prefixed UTF-8 string with the length checked before slicing.
    pub fn read_string(&mut self, version: u32) -> Result<String> {
        let len = self.read_length(version)?;
        let start = self.pos;
        let n = usize::try_from(len).map_err(|_| GgufMetadataError::LengthOverflow { what: "string", length: len })?;
        if n > self.remaining() {
            return Err(GgufMetadataError::LengthOverflow { what: "string", length: len });
        }
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| GgufMetadataError::InvalidUtf8 { offset: start })
    }
}

/// Smallest possible encoded size of a value of this type (for length guards).
fn min_encoded_size(type_id: u32, version: u32) -> Option<usize> {
    let len_bytes = if version == GGUF_V2 { 4 } else { 8 };
    Some(match type_id {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        8 => len_bytes,
        9 => 4 + len_bytes,
        _ => return None,
    })
}

/// Decode one value of `type_id` from the cursor.
pub fn decode_value(cursor: &mut Cursor<'_>, type_id: u32, version: u32, depth: usize) -> Result<GgufValue> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(GgufMetadataError::NestingTooDeep);
    }
    Ok(match type_id {
        0 => GgufValue::UInt8(cursor.read_u8()?),
        1 => GgufValue::Int8(cursor.read_i8()?),
        2 => GgufValue::UInt16(cursor.read_u16()?),
        3 => GgufValue::Int16(cursor.read_i16()?),
        4 => GgufValue::UInt32(cursor.read_u32()?),
        5 => GgufValue::Int32(cursor.read_i32()?),
        6 => GgufValue::Float32(cursor.read_f32()?),
        7 => match cursor.read_u8()? {
            0 => GgufValue::Bool(false),
            1 => GgufValue::Bool(true),
            other => return Err(GgufMetadataError::InvalidBool(other)),
        },
        8 => GgufValue::String(cursor.read_string(version)?),
        9 => {
            let elem_type = cursor.read_u32()?;
            let elem_size = min_encoded_size(elem_type, version)
                .ok_or(GgufMetadataError::UnknownType(elem_type))?;
            let len = cursor.read_length(version)?;
            let count = usize::try_from(len)
                .map_err(|_| GgufMetadataError::LengthOverflow { what: "array", length: len })?;
            // Every element costs at least elem_size bytes; reject lengths the
            // remaining input cannot possibly satisfy before allocating.
            if elem_size > 0 && count > cursor.remaining() / elem_size {
                return Err(GgufMetadataError::LengthOverflow { what: "array", length: len });
            }
            let mut items = Vec::new();
            items.try_reserve(count).map_err(|_| GgufMetadataError::LengthOverflow { what: "array", length: len })?;
            for _ in 0..count {
                items.push(decode_value(cursor, elem_type, version, depth + 1)?);
            }
            GgufValue::Array(items)
        }
        10 => GgufValue::UInt64(cursor.read_u64()?),
        11 => GgufValue::Int64(cursor.read_i64()?),
        12 => GgufValue::Float64(cursor.read_f64()?),
        other => return Err(GgufMetadataError::UnknownType(other)),
    })
}

/// Decoded metadata section: ordered (key, value) pairs + bytes consumed.
#[derive(Debug, Clone, PartialEq)]
pub struct MetadataSection {
    pub entries: Vec<(String, GgufValue)>,
    pub consumed: usize,
}

impl MetadataSection {
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

/// Decode a metadata section starting at `offset` (count, then key/type/value
/// triples). `version` selects u32 (v2) or u64 (v3) length prefixes.
pub fn decode_metadata_at(data: &[u8], offset: usize, version: u32) -> Result<MetadataSection> {
    if version != GGUF_V2 && version != GGUF_V3 {
        return Err(GgufMetadataError::UnsupportedVersion(version));
    }
    let mut cursor = Cursor::new(data);
    cursor.pos = offset;
    let count_raw = cursor.read_length(version)?;
    let count = usize::try_from(count_raw)
        .map_err(|_| GgufMetadataError::LengthOverflow { what: "metadata count", length: count_raw })?;
    // Each entry costs at least: 1-byte key length + 4-byte type id.
    let min_entry = if version == GGUF_V2 { 4 + 4 } else { 8 + 4 };
    if count > cursor.remaining().saturating_add(min_entry) / min_entry && count > 0 && cursor.remaining() < count.saturating_mul(min_entry) {
        return Err(GgufMetadataError::LengthOverflow { what: "metadata count", length: count_raw });
    }
    let mut entries = Vec::new();
    entries.try_reserve(count).map_err(|_| GgufMetadataError::LengthOverflow { what: "metadata count", length: count_raw })?;
    for _ in 0..count {
        let key = cursor.read_string(version)?;
        let type_id = cursor.read_u32()?;
        let value = decode_value(&mut cursor, type_id, version, 0)?;
        entries.push((key, value));
    }
    Ok(MetadataSection { entries, consumed: cursor.position() - offset })
}

/// Decode the metadata section of a whole GGUF file: validates the `GGUF`
/// magic and header counts, then decodes every key/value pair.
pub fn parse_gguf_metadata(data: &[u8]) -> Result<MetadataSection> {
    let mut cursor = Cursor::new(data);
    let magic = cursor.take(4)?;
    if magic != b"GGUF" {
        return Err(GgufMetadataError::BadMagic);
    }
    let version = cursor.read_u32()?;
    if version != GGUF_V2 && version != GGUF_V3 {
        return Err(GgufMetadataError::UnsupportedVersion(version));
    }
    let _tensor_count = cursor.read_length(version)?;
    decode_metadata_at(data, cursor.position(), version)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc_string(s: &str, version: u32) -> Vec<u8> {
        let mut out = Vec::new();
        if version == GGUF_V2 {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        } else {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        }
        out.extend_from_slice(s.as_bytes());
        out
    }

    fn entry(key: &str, type_id: u32, payload: &[u8], version: u32) -> Vec<u8> {
        let mut out = enc_string(key, version);
        out.extend_from_slice(&type_id.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn section(entries: Vec<Vec<u8>>, version: u32) -> Vec<u8> {
        let mut out = Vec::new();
        if version == GGUF_V2 {
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        } else {
            out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        }
        for e in entries {
            out.extend_from_slice(&e);
        }
        out
    }

    fn decode_all(entries: Vec<Vec<u8>>, version: u32) -> MetadataSection {
        let bytes = section(entries, version);
        let got = decode_metadata_at(&bytes, 0, version).expect("decode");
        assert_eq!(got.consumed, bytes.len(), "decoder must consume exactly the section");
        got
    }

    #[test]
    fn decodes_all_13_scalar_and_string_types() {
        let v = GGUF_V3;
        let got = decode_all(vec![
            entry("u8", 0, &[200], v),
            entry("i8", 1, &[(-5i8) as u8], v),
            entry("u16", 2, &513u16.to_le_bytes(), v),
            entry("i16", 3, &(-513i16).to_le_bytes(), v),
            entry("u32", 4, &70000u32.to_le_bytes(), v),
            entry("i32", 5, &(-70000i32).to_le_bytes(), v),
            entry("f32", 6, &1.5f32.to_le_bytes(), v),
            entry("b_true", 7, &[1], v),
            entry("b_false", 7, &[0], v),
            entry("s", 8, &enc_string("llama", v), v),
            entry("u64", 10, &u64::MAX.to_le_bytes(), v),
            entry("i64", 11, &i64::MIN.to_le_bytes(), v),
            entry("f64", 12, &(-2.25f64).to_le_bytes(), v),
        ], v);
        assert_eq!(got.entries.len(), 13);
        assert_eq!(got.get("u8"), Some(&GgufValue::UInt8(200)));
        assert_eq!(got.get("i8"), Some(&GgufValue::Int8(-5)));
        assert_eq!(got.get("u16"), Some(&GgufValue::UInt16(513)));
        assert_eq!(got.get("i16"), Some(&GgufValue::Int16(-513)));
        assert_eq!(got.get("u32"), Some(&GgufValue::UInt32(70000)));
        assert_eq!(got.get("i32"), Some(&GgufValue::Int32(-70000)));
        match got.get("f32") {
            Some(GgufValue::Float32(f)) => assert_eq!(f.to_bits(), 1.5f32.to_bits()),
            other => panic!("f32: {other:?}"),
        }
        assert_eq!(got.get("b_true"), Some(&GgufValue::Bool(true)));
        assert_eq!(got.get("b_false"), Some(&GgufValue::Bool(false)));
        assert_eq!(got.get("s").and_then(|v| v.as_str()), Some("llama"));
        assert_eq!(got.get("u64"), Some(&GgufValue::UInt64(u64::MAX)));
        assert_eq!(got.get("i64"), Some(&GgufValue::Int64(i64::MIN)));
        match got.get("f64") {
            Some(GgufValue::Float64(f)) => assert_eq!(f.to_bits(), (-2.25f64).to_bits()),
            other => panic!("f64: {other:?}"),
        }
        // type ids round-trip
        for (key, value) in &got.entries {
            assert_eq!(value.type_id(), match key.as_str() {
                "u8" => 0, "i8" => 1, "u16" => 2, "i16" => 3, "u32" => 4, "i32" => 5,
                "f32" => 6, "b_true" | "b_false" => 7, "s" => 8, "u64" => 10,
                "i64" => 11, "f64" => 12, _ => unreachable!(),
            });
        }
    }

    #[test]
    fn decodes_nested_arrays_v2_and_v3() {
        for version in [GGUF_V2, GGUF_V3] {
            // string array
            let mut sarr = 8u32.to_le_bytes().to_vec();
            if version == GGUF_V3 { sarr.extend_from_slice(&2u64.to_le_bytes()); } else { sarr.extend_from_slice(&2u32.to_le_bytes()); }
            sarr.extend_from_slice(&enc_string("a", version));
            sarr.extend_from_slice(&enc_string("bc", version));
            // float array
            let mut farr = 6u32.to_le_bytes().to_vec();
            if version == GGUF_V3 { farr.extend_from_slice(&3u64.to_le_bytes()); } else { farr.extend_from_slice(&3u32.to_le_bytes()); }
            for f in [0.5f32, 1.5, -0.25] { farr.extend_from_slice(&f.to_le_bytes()); }
            // int array-of-arrays: ARRAY(ARRAY(i32)) = [[1,2],[]]
            let mut inner1 = 5u32.to_le_bytes().to_vec();
            if version == GGUF_V3 { inner1.extend_from_slice(&2u64.to_le_bytes()); } else { inner1.extend_from_slice(&2u32.to_le_bytes()); }
            inner1.extend_from_slice(&1i32.to_le_bytes());
            inner1.extend_from_slice(&2i32.to_le_bytes());
            let mut inner2 = 5u32.to_le_bytes().to_vec();
            if version == GGUF_V3 { inner2.extend_from_slice(&0u64.to_le_bytes()); } else { inner2.extend_from_slice(&0u32.to_le_bytes()); }
            let mut narr = 9u32.to_le_bytes().to_vec();
            if version == GGUF_V3 { narr.extend_from_slice(&2u64.to_le_bytes()); } else { narr.extend_from_slice(&2u32.to_le_bytes()); }
            narr.extend_from_slice(&inner1);
            narr.extend_from_slice(&inner2);

            let got = decode_all(vec![
                entry("strs", 9, &sarr, version),
                entry("floats", 9, &farr, version),
                entry("nested", 9, &narr, version),
            ], version);
            assert_eq!(got.get("strs"), Some(&GgufValue::Array(vec![
                GgufValue::String("a".into()), GgufValue::String("bc".into())])));
            match got.get("nested") {
                Some(GgufValue::Array(rows)) => {
                    assert_eq!(rows.len(), 2);
                    assert_eq!(rows[0], GgufValue::Array(vec![GgufValue::Int32(1), GgufValue::Int32(2)]));
                    assert_eq!(rows[1], GgufValue::Array(vec![]));
                }
                other => panic!("nested: {other:?}"),
            }
        }
    }

    #[test]
    fn malformed_inputs_error_instead_of_panicking() {
        let v = GGUF_V3;
        // truncated scalar
        let bytes = section(vec![entry("x", 4, &[1, 2], v)], v);
        assert!(matches!(decode_metadata_at(&bytes, 0, v), Err(GgufMetadataError::Truncated { .. })));
        // unknown type id 99
        let bytes = section(vec![entry("x", 99, &[0], v)], v);
        assert_eq!(decode_metadata_at(&bytes, 0, v), Err(GgufMetadataError::UnknownType(99)));
        // invalid bool byte 7
        let bytes = section(vec![entry("x", 7, &[7], v)], v);
        assert_eq!(decode_metadata_at(&bytes, 0, v), Err(GgufMetadataError::InvalidBool(7)));
        // invalid UTF-8 string payload
        let mut bad = 2u64.to_le_bytes().to_vec();
        bad.extend_from_slice(&[0xFF, 0xFE]);
        let bytes = section(vec![entry("x", 8, &bad, v)], v);
        assert!(matches!(decode_metadata_at(&bytes, 0, v), Err(GgufMetadataError::InvalidUtf8 { .. })));
        // absurd array length must be rejected before allocation
        let mut huge = 6u32.to_le_bytes().to_vec();
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        let bytes = section(vec![entry("x", 9, &huge, v)], v);
        assert!(matches!(decode_metadata_at(&bytes, 0, v), Err(GgufMetadataError::LengthOverflow { .. })));
        // unsupported version
        assert_eq!(decode_metadata_at(&[1, 0, 0, 0, 0, 0, 0, 0], 0, 9),
                   Err(GgufMetadataError::UnsupportedVersion(9)));
        // bad magic + truncated header
        assert_eq!(parse_gguf_metadata(b"NOPE...."), Err(GgufMetadataError::BadMagic));
        assert!(parse_gguf_metadata(b"GG").is_err());
    }

    #[test]
    fn golden_fixture_metadata_matches_exactly() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures/golden_llama_tiny/model_f32.gguf");
        let data = std::fs::read(&path).expect("golden GGUF fixture must exist");
        let md = parse_gguf_metadata(&data).expect("decode golden metadata");
        assert_eq!(md.entries.len(), 10, "f32 fixture carries 10 KV pairs: {:?}", md.entries.iter().map(|(k, _)| k).collect::<Vec<_>>());
        assert_eq!(md.get("general.architecture").and_then(|v| v.as_str()), Some("llama"));
        assert_eq!(md.get("general.name").and_then(|v| v.as_str()), Some("golden-llama-tiny"));
        assert_eq!(md.get("general.alignment"), Some(&GgufValue::UInt32(32)));
        assert_eq!(md.get("llama.block_count"), Some(&GgufValue::UInt32(2)));
        assert_eq!(md.get("llama.embedding_length"), Some(&GgufValue::UInt32(64)));
        assert_eq!(md.get("llama.attention.head_count"), Some(&GgufValue::UInt32(4)));
        assert_eq!(md.get("llama.attention.head_count_kv"), Some(&GgufValue::UInt32(2)));
        assert_eq!(md.get("llama.feed_forward_length"), Some(&GgufValue::UInt32(128)));
        assert_eq!(md.get("llama.context_length"), Some(&GgufValue::UInt32(256)));
        match md.get("llama.rope.freq_base") {
            Some(GgufValue::Float32(f)) => assert_eq!(f.to_bits(), 10000.0f32.to_bits()),
            other => panic!("rope.freq_base: {other:?}"),
        }
        // Q8_0 fixture carries the same 10 plus atlas.q8_scales_json (string).
        let path8 = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures/golden_llama_tiny/model_q8_0.gguf");
        let data8 = std::fs::read(&path8).expect("q8 GGUF fixture must exist");
        let md8 = parse_gguf_metadata(&data8).expect("decode q8 metadata");
        assert_eq!(md8.entries.len(), 11);
        let scales = md8.get("atlas.q8_scales_json").and_then(|v| v.as_str()).expect("scales json string");
        assert!(scales.contains("model.embed_tokens.weight"), "scales cover embed_tokens");
    }

    use std::path::PathBuf;
}
