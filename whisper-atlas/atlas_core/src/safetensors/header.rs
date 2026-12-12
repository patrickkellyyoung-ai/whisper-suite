//! Safetensors header parsing with strict tensor byte-range validation.

use std::fmt;

const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorHeader {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Relative to the start of the safetensors data section.
    pub start: u64,
    /// Exclusive, relative to the start of the safetensors data section.
    pub end: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub tensors: Vec<TensorHeader>,
    pub data_start: u64,
    pub data_size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderError {
    Truncated { needed: usize, actual: usize },
    HeaderTooLarge { length: u64, max: usize },
    InvalidJson { offset: usize, reason: &'static str },
    InvalidField { tensor: String, field: &'static str },
    UnsupportedDtype { tensor: String, dtype: String },
    ShapeOverflow { tensor: String },
    InvalidOffsets { tensor: String, start: u64, end: u64 },
    NonMonotonicOffsets { tensor: String, start: u64, previous_end: u64 },
    OutOfBounds { tensor: String, end: u64, data_size: u64 },
    ByteSizeMismatch { tensor: String, expected: u64, actual: u64 },
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { needed, actual } => write!(f, "truncated safetensors header: need {needed} bytes, got {actual}"),
            Self::HeaderTooLarge { length, max } => write!(f, "safetensors header length {length} exceeds limit {max}"),
            Self::InvalidJson { offset, reason } => write!(f, "invalid safetensors JSON at byte {offset}: {reason}"),
            Self::InvalidField { tensor, field } => write!(f, "tensor {tensor:?} has invalid or missing field {field:?}"),
            Self::UnsupportedDtype { tensor, dtype } => write!(f, "tensor {tensor:?} uses unsupported dtype {dtype:?}"),
            Self::ShapeOverflow { tensor } => write!(f, "tensor {tensor:?} shape product overflows u64"),
            Self::InvalidOffsets { tensor, start, end } => write!(f, "tensor {tensor:?} has invalid offsets [{start}, {end})"),
            Self::NonMonotonicOffsets { tensor, start, previous_end } => write!(f, "tensor {tensor:?} starts at {start} before previous end {previous_end}"),
            Self::OutOfBounds { tensor, end, data_size } => write!(f, "tensor {tensor:?} ends at {end}, past data size {data_size}"),
            Self::ByteSizeMismatch { tensor, expected, actual } => write!(f, "tensor {tensor:?} byte size is {actual}, expected {expected}"),
        }
    }
}

impl std::error::Error for HeaderError {}

/// Parse the 8-byte length prefix and JSON header, validating every tensor
/// range against the actual file length before returning any tensor records.
pub fn parse_header(file: &[u8]) -> Result<SafetensorsHeader, HeaderError> {
    if file.len() < 8 {
        return Err(HeaderError::Truncated { needed: 8, actual: file.len() });
    }
    let header_len = u64::from_le_bytes(file[..8].try_into().expect("eight-byte prefix"));
    if header_len > MAX_HEADER_BYTES as u64 {
        return Err(HeaderError::HeaderTooLarge { length: header_len, max: MAX_HEADER_BYTES });
    }
    let header_len = usize::try_from(header_len).map_err(|_| HeaderError::HeaderTooLarge {
        length: header_len, max: MAX_HEADER_BYTES,
    })?;
    let data_start_usize = 8usize.checked_add(header_len).ok_or(HeaderError::HeaderTooLarge {
        length: header_len as u64, max: MAX_HEADER_BYTES,
    })?;
    if file.len() < data_start_usize {
        return Err(HeaderError::Truncated { needed: data_start_usize, actual: file.len() });
    }
    let json = std::str::from_utf8(&file[8..data_start_usize]).map_err(|_| HeaderError::InvalidJson {
        offset: 8, reason: "header is not UTF-8",
    })?;
    let mut parser = JsonParser { source: json, pos: 0 };
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != json.len() {
        return Err(parser.error("trailing bytes after JSON value"));
    }
    let object = root.as_object().ok_or(HeaderError::InvalidJson { offset: 0, reason: "top-level value must be an object" })?;
    let data_size = (file.len() - data_start_usize) as u64;
    let mut tensors = Vec::with_capacity(object.len());
    let mut previous_end = 0u64;

    for (name, value) in object {
        if name == "__metadata__" {
            continue;
        }
        let fields = value.as_object().ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "descriptor" })?;
        let dtype = fields.iter().find(|(k, _)| k == "dtype")
            .and_then(|(_, v)| v.as_str()).ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "dtype" })?;
        let width = dtype_width(dtype).ok_or_else(|| HeaderError::UnsupportedDtype { tensor: name.clone(), dtype: dtype.to_owned() })?;
        let shape_values = fields.iter().find(|(k, _)| k == "shape")
            .and_then(|(_, v)| v.as_array()).ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "shape" })?;
        let mut shape = Vec::with_capacity(shape_values.len());
        let mut elements = 1u64;
        for value in shape_values {
            let dim = value.as_u64().ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "shape" })?;
            elements = elements.checked_mul(dim).ok_or_else(|| HeaderError::ShapeOverflow { tensor: name.clone() })?;
            shape.push(dim);
        }
        let offsets = fields.iter().find(|(k, _)| k == "data_offsets")
            .and_then(|(_, v)| v.as_array()).ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "data_offsets" })?;
        if offsets.len() != 2 {
            return Err(HeaderError::InvalidField { tensor: name.clone(), field: "data_offsets" });
        }
        let start = offsets[0].as_u64().ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "data_offsets" })?;
        let end = offsets[1].as_u64().ok_or_else(|| HeaderError::InvalidField { tensor: name.clone(), field: "data_offsets" })?;
        if start > end {
            return Err(HeaderError::InvalidOffsets { tensor: name.clone(), start, end });
        }
        if start < previous_end {
            return Err(HeaderError::NonMonotonicOffsets { tensor: name.clone(), start, previous_end });
        }
        if end > data_size {
            return Err(HeaderError::OutOfBounds { tensor: name.clone(), end, data_size });
        }
        let expected = elements.checked_mul(width).ok_or_else(|| HeaderError::ShapeOverflow { tensor: name.clone() })?;
        let actual = end - start;
        if actual != expected {
            return Err(HeaderError::ByteSizeMismatch { tensor: name.clone(), expected, actual });
        }
        previous_end = end;
        tensors.push(TensorHeader { name: name.clone(), dtype: dtype.to_owned(), shape, start, end });
    }
    Ok(SafetensorsHeader { tensors, data_start: data_start_usize as u64, data_size })
}

fn dtype_width(dtype: &str) -> Option<u64> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => Some(1),
        _ => None,
    }
}

#[derive(Debug)]
enum JsonValue {
    Object(Vec<(String, JsonValue)>),
    Array(Vec<JsonValue>),
    String(String),
    Number(String),
    Other,
}

impl JsonValue {
    fn as_object(&self) -> Option<&[(String, JsonValue)]> { if let Self::Object(v) = self { Some(v) } else { None } }
    fn as_array(&self) -> Option<&[JsonValue]> { if let Self::Array(v) = self { Some(v) } else { None } }
    fn as_str(&self) -> Option<&str> { if let Self::String(v) = self { Some(v) } else { None } }
    fn as_u64(&self) -> Option<u64> { if let Self::Number(v) = self { v.parse().ok() } else { None } }
}

struct JsonParser<'a> { source: &'a str, pos: usize }

impl JsonParser<'_> {
    fn error(&self, reason: &'static str) -> HeaderError { HeaderError::InvalidJson { offset: self.pos, reason } }
    fn skip_ws(&mut self) { while self.source.as_bytes().get(self.pos).is_some_and(u8::is_ascii_whitespace) { self.pos += 1; } }
    fn eat(&mut self, byte: u8) -> bool { self.skip_ws(); if self.source.as_bytes().get(self.pos) == Some(&byte) { self.pos += 1; true } else { false } }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, HeaderError> {
        if depth > MAX_JSON_DEPTH { return Err(self.error("JSON nesting is too deep")); }
        self.skip_ws();
        match self.source.as_bytes().get(self.pos).copied() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            Some(b't') if self.consume_literal("true") => Ok(JsonValue::Other),
            Some(b'f') if self.consume_literal("false") => Ok(JsonValue::Other),
            Some(b'n') if self.consume_literal("null") => Ok(JsonValue::Other),
            _ => Err(self.error("expected JSON value")),
        }
    }

    fn consume_literal(&mut self, literal: &str) -> bool {
        if self.source[self.pos..].starts_with(literal) { self.pos += literal.len(); true } else { false }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, HeaderError> {
        self.pos += 1;
        let mut entries = Vec::new();
        if self.eat(b'}') { return Ok(JsonValue::Object(entries)); }
        loop {
            self.skip_ws();
            if self.source.as_bytes().get(self.pos) != Some(&b'"') { return Err(self.error("expected object key")); }
            let key = self.parse_string()?;
            if !self.eat(b':') { return Err(self.error("expected colon after object key")); }
            let value = self.parse_value(depth)?;
            entries.push((key, value));
            if self.eat(b'}') { break; }
            if !self.eat(b',') { return Err(self.error("expected comma in object")); }
        }
        Ok(JsonValue::Object(entries))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, HeaderError> {
        self.pos += 1;
        let mut values = Vec::new();
        if self.eat(b']') { return Ok(JsonValue::Array(values)); }
        loop {
            values.push(self.parse_value(depth)?);
            if self.eat(b']') { break; }
            if !self.eat(b',') { return Err(self.error("expected comma in array")); }
        }
        Ok(JsonValue::Array(values))
    }

    fn parse_string(&mut self) -> Result<String, HeaderError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let ch = self.source[self.pos..].chars().next().ok_or_else(|| self.error("unterminated string"))?;
            self.pos += ch.len_utf8();
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let escaped = self.source[self.pos..].chars().next().ok_or_else(|| self.error("unfinished escape"))?;
                    self.pos += escaped.len_utf8();
                    match escaped {
                        '"' => out.push('"'), '\\' => out.push('\\'), '/' => out.push('/'),
                        'b' => out.push('\u{0008}'), 'f' => out.push('\u{000c}'), 'n' => out.push('\n'),
                        'r' => out.push('\r'), 't' => out.push('\t'), 'u' => out.push(self.parse_unicode_escape()?),
                        _ => return Err(self.error("invalid string escape")),
                    }
                }
                c if c < ' ' => return Err(self.error("control byte in string")),
                c => out.push(c),
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, HeaderError> {
        let end = self.pos.checked_add(4).ok_or_else(|| self.error("bad unicode escape"))?;
        let digits = self.source.get(self.pos..end).ok_or_else(|| self.error("short unicode escape"))?;
        let value = u32::from_str_radix(digits, 16).map_err(|_| self.error("bad unicode escape"))?;
        self.pos = end;
        char::from_u32(value).filter(|c| !(0xD800..=0xDFFF).contains(&(*c as u32)))
            .ok_or_else(|| self.error("unsupported unicode surrogate"))
    }

    fn parse_number(&mut self) -> Result<String, HeaderError> {
        let start = self.pos;
        let bytes = self.source.as_bytes();
        if bytes.get(self.pos) == Some(&b'-') { self.pos += 1; }
        let first_digit = self.pos;
        while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) { self.pos += 1; }
        if self.pos == first_digit { return Err(self.error("invalid number")); }
        if bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let fraction_start = self.pos;
            while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) { self.pos += 1; }
            if self.pos == fraction_start { return Err(self.error("invalid fraction")); }
        }
        if matches!(bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(bytes.get(self.pos), Some(b'+' | b'-')) { self.pos += 1; }
            let exponent_start = self.pos;
            while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) { self.pos += 1; }
            if self.pos == exponent_start { return Err(self.error("invalid exponent")); }
        }
        Ok(self.source[start..self.pos].to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(json: &str, data: &[u8]) -> Vec<u8> {
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(json.as_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn parses_valid_header_and_checks_exact_dtype_byte_size() {
        let parsed = parse_header(&file(r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"__metadata__":{"format":"pt"}}"#, &[0; 8])).unwrap();
        assert_eq!(parsed.data_size, 8);
        assert_eq!(parsed.tensors[0].name, "weight");
        assert_eq!(parsed.tensors[0].shape, vec![2]);
        assert_eq!(parsed.tensors[0].end, 8);
    }

    #[test]
    fn rejects_overlap_truncation_and_byte_size_mismatch() {
        let overlap = file(r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#, &[0; 3]);
        assert!(matches!(parse_header(&overlap), Err(HeaderError::NonMonotonicOffsets { .. })));
        let truncated = file(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[0; 4]);
        assert!(matches!(parse_header(&truncated), Err(HeaderError::OutOfBounds { .. })));
        let wrong_width = file(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, &[0; 4]);
        assert!(matches!(parse_header(&wrong_width), Err(HeaderError::ByteSizeMismatch { .. })));
    }

    #[test]
    fn rejects_bad_prefix_and_unsupported_dtype() {
        assert!(matches!(parse_header(&[0; 7]), Err(HeaderError::Truncated { .. })));
        let unsupported = file(r#"{"a":{"dtype":"Q4_0","shape":[2],"data_offsets":[0,0]}}"#, &[]);
        assert!(matches!(parse_header(&unsupported), Err(HeaderError::UnsupportedDtype { .. })));
    }

    // ---- ATLAS-059 acceptance: golden fixture + bad_header + 100MB cap --

    fn golden_path(rel: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures/golden_llama_tiny")
            .join(rel)
    }

    #[test]
    fn golden_single_safetensors_parses_exactly() {
        let data = std::fs::read(golden_path("single_safetensors/model.safetensors"))
            .expect("golden single safetensors fixture");
        let parsed = parse_header(&data).expect("valid fixture must parse");
        assert_eq!(parsed.tensors.len(), 21);
        assert_eq!(parsed.data_start + parsed.data_size, data.len() as u64);
        assert!(parsed.tensors.iter().all(|t| t.dtype == "F32"));
        let embed = parsed.tensors.iter()
            .find(|t| t.name == "model.embed_tokens.weight")
            .expect("embed_tokens tensor present");
        assert_eq!(embed.shape, vec![256, 64]);
        assert_eq!(embed.end - embed.start, 256 * 64 * 4);
        // Every range is in-bounds and byte-exact (validator already
        // enforces this; assert the observable contract directly).
        for t in &parsed.tensors {
            let numel: u64 = t.shape.iter().product();
            assert_eq!(t.end - t.start, numel * 4, "tensor {}", t.name);
        }
    }

    #[test]
    fn bad_header_fixture_is_rejected_safely() {
        let data = std::fs::read(golden_path("corrupt/bad_header.safetensors"))
            .expect("bad_header fixture");
        assert!(parse_header(&data).is_err(), "corrupt header must be rejected, not parsed");
        // Short prefixes of a valid file are likewise safe errors.
        let good = std::fs::read(golden_path("single_safetensors/model.safetensors")).unwrap();
        for n in [0usize, 3, 7, 8, 40] {
            assert!(parse_header(&good[..n]).is_err(), "prefix of {n} bytes must error");
        }
    }

    #[test]
    fn header_length_is_capped_at_100mb() {
        let too_big = ((100 * 1024 * 1024) as u64 + 1).to_le_bytes().to_vec();
        assert!(matches!(
            parse_header(&too_big),
            Err(HeaderError::HeaderTooLarge { length, max })
                if length == (100 * 1024 * 1024 + 1) && max == 100 * 1024 * 1024
        ));
        // Exactly at the cap is NOT HeaderTooLarge (it fails later on
        // truncation/JSON instead) - the cap is an exclusive bound.
        let at_cap = (100 * 1024 * 1024u64).to_le_bytes().to_vec();
        assert!(!matches!(parse_header(&at_cap), Err(HeaderError::HeaderTooLarge { .. })));
    }
}
