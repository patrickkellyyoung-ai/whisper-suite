//! Zero-copy Safetensors reader (ATLAS-061).
//!
//! `SafetensorsReader` maps a `.safetensors` file read-only
//! ([`crate::mmap_file::MmapFile`]), parses and strictly validates the JSON
//! header, and hands out **borrowed `&[u8]` slices that point straight into
//! the mapping**. No tensor byte is copied. The mapping sits behind an `Arc`,
//! so a [`TensorView`] keeps it alive after the reader is dropped.
//!
//! File layout: `u64 LE header_len | header_len bytes of UTF-8 JSON | data`.
//! The header maps tensor name -> `{"dtype", "shape", "data_offsets":[b, e]}`
//! (offsets relative to the start of the data section) plus an optional
//! `"__metadata__"` string map.
//!
//! Validation mirrors the reference implementation so a file that this reader
//! accepts is one every other loader accepts: header length bounded and inside
//! the file, strict JSON (no duplicate keys, no trailing junk), known dtypes,
//! `e - b == numel * dtype_size` (checked arithmetic), and the tensors must
//! tile the data section exactly - sorted by offset, no gaps, no overlaps, no
//! trailing bytes.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::mmap_file::MmapFile;

/// Largest JSON header accepted (same bound as the reference loader).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;
const MAX_JSON_DEPTH: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl Dtype {
    pub fn parse(s: &str) -> Option<Dtype> {
        Some(match s {
            "F64" => Dtype::F64,
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "I16" => Dtype::I16,
            "I8" => Dtype::I8,
            "U64" => Dtype::U64,
            "U32" => Dtype::U32,
            "U16" => Dtype::U16,
            "U8" => Dtype::U8,
            "BOOL" => Dtype::Bool,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E5M2" => Dtype::F8E5M2,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::F64 => "F64",
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::I64 => "I64",
            Dtype::I32 => "I32",
            Dtype::I16 => "I16",
            Dtype::I8 => "I8",
            Dtype::U64 => "U64",
            Dtype::U32 => "U32",
            Dtype::U16 => "U16",
            Dtype::U8 => "U8",
            Dtype::Bool => "BOOL",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E5M2 => "F8_E5M2",
        }
    }

    /// Bytes per element.
    pub fn size(self) -> u64 {
        match self {
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F16 | Dtype::BF16 | Dtype::I16 | Dtype::U16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::Bool | Dtype::F8E4M3 | Dtype::F8E5M2 => 1,
        }
    }
}

#[derive(Debug)]
pub enum ReaderError {
    Io(io::Error),
    /// File shorter than the 8-byte length prefix.
    TooShort { actual: usize },
    HeaderTooLarge { len: u64, max: u64 },
    /// `8 + header_len` runs past the end of the file.
    HeaderOutOfBounds { header_len: u64, file_len: u64 },
    /// The header is not valid JSON (message includes the byte offset).
    InvalidJson(String),
    /// Valid JSON but not a safetensors header (wrong shape/types).
    InvalidHeader(String),
    UnknownDtype { tensor: String, dtype: String },
    /// `data_offsets` span disagrees with `numel * dtype_size`.
    SizeMismatch { tensor: String, expected: u64, actual: u64 },
    /// Arithmetic overflow computing a size.
    Overflow { tensor: String },
    /// Tensors leave a hole before `tensor`.
    Gap { tensor: String, expected_start: u64, actual_start: u64 },
    /// `tensor` starts before the previous one ends.
    Overlap { tensor: String },
    /// Tensors end before the data section does.
    TrailingBytes { covered: u64, data_len: u64 },
    TensorNotFound(String),
}

impl fmt::Display for ReaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReaderError::Io(e) => write!(f, "io error: {e}"),
            ReaderError::TooShort { actual } => write!(f, "file has {actual} bytes, need at least 8"),
            ReaderError::HeaderTooLarge { len, max } => write!(f, "header length {len} exceeds limit {max}"),
            ReaderError::HeaderOutOfBounds { header_len, file_len } => {
                write!(f, "header length {header_len} does not fit in a {file_len}-byte file")
            }
            ReaderError::InvalidJson(m) => write!(f, "invalid header json: {m}"),
            ReaderError::InvalidHeader(m) => write!(f, "invalid safetensors header: {m}"),
            ReaderError::UnknownDtype { tensor, dtype } => write!(f, "tensor '{tensor}' has unknown dtype '{dtype}'"),
            ReaderError::SizeMismatch { tensor, expected, actual } => {
                write!(f, "tensor '{tensor}' spans {actual} bytes but shape*dtype needs {expected}")
            }
            ReaderError::Overflow { tensor } => write!(f, "size overflow for tensor '{tensor}'"),
            ReaderError::Gap { tensor, expected_start, actual_start } => {
                write!(f, "gap before '{tensor}': expected start {expected_start}, got {actual_start}")
            }
            ReaderError::Overlap { tensor } => write!(f, "tensor '{tensor}' overlaps the previous tensor"),
            ReaderError::TrailingBytes { covered, data_len } => {
                write!(f, "tensors cover {covered} of {data_len} data bytes")
            }
            ReaderError::TensorNotFound(n) => write!(f, "tensor '{n}' not found"),
        }
    }
}

impl std::error::Error for ReaderError {}

impl From<io::Error> for ReaderError {
    fn from(e: io::Error) -> Self {
        ReaderError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, ReaderError>;

// ------------------------------------------------------------------------ JSON
/// Minimal strict JSON value. Numbers keep their source text so integers stay exact.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub(crate) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Exact non-negative integer (plain digits only).
    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(s) if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => s.parse().ok(),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn err<T>(&self, msg: &str) -> std::result::Result<T, String> {
        Err(format!("{msg} at byte {}", self.i))
    }

    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> std::result::Result<(), String> {
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            self.err(&format!("expected '{}'", c as char))
        }
    }

    fn value(&mut self, depth: usize) -> std::result::Result<Json, String> {
        if depth > MAX_JSON_DEPTH {
            return self.err("nesting too deep");
        }
        self.ws();
        match self.s.get(self.i) {
            None => self.err("unexpected end of input"),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal(b"true", Json::Bool(true)),
            Some(b'f') => self.literal(b"false", Json::Bool(false)),
            Some(b'n') => self.literal(b"null", Json::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            Some(_) => self.err("unexpected character"),
        }
    }

    fn literal(&mut self, word: &[u8], v: Json) -> std::result::Result<Json, String> {
        if self.s[self.i..].starts_with(word) {
            self.i += word.len();
            Ok(v)
        } else {
            self.err("invalid literal")
        }
    }

    fn number(&mut self) -> std::result::Result<Json, String> {
        let start = self.i;
        if self.s.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        let digits = |p: &mut Self| {
            let b = p.i;
            while p.i < p.s.len() && p.s[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i - b
        };
        if self.s.get(self.i) == Some(&b'0') {
            self.i += 1;
        } else if digits(self) == 0 {
            return self.err("invalid number");
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            if digits(self) == 0 {
                return self.err("invalid fraction");
            }
        }
        if matches!(self.s.get(self.i), Some(b'e') | Some(b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                return self.err("invalid exponent");
            }
        }
        Ok(Json::Num(String::from_utf8_lossy(&self.s[start..self.i]).into_owned()))
    }

    fn hex4(&mut self) -> std::result::Result<u32, String> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| format!("short \\u escape at byte {}", self.i))?;
        let txt = std::str::from_utf8(h).map_err(|_| format!("bad \\u escape at byte {}", self.i))?;
        let v = u32::from_str_radix(txt, 16).map_err(|_| format!("bad \\u escape at byte {}", self.i))?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> std::result::Result<String, String> {
        self.eat(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.s.get(self.i) else {
                return self.err("unterminated string");
            };
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.s.get(self.i) else {
                        return self.err("unterminated escape");
                    };
                    self.i += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = if (0xD800..0xDC00).contains(&hi) {
                                if self.s.get(self.i) == Some(&b'\\') && self.s.get(self.i + 1) == Some(&b'u') {
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return self.err("invalid low surrogate");
                                    }
                                    0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                                } else {
                                    return self.err("unpaired high surrogate");
                                }
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return self.err("unpaired low surrogate");
                            } else {
                                hi
                            };
                            char::from_u32(cp).ok_or_else(|| format!("invalid code point at byte {}", self.i))?
                        }
                        _ => return self.err("invalid escape"),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                0x00..=0x1f => return self.err("control character in string"),
                _ => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| format!("invalid utf-8 in string ending at byte {}", self.i))
    }

    fn array(&mut self, depth: usize) -> std::result::Result<Json, String> {
        self.eat(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.s.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.ws();
            match self.s.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return self.err("expected ',' or ']'"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> std::result::Result<Json, String> {
        self.eat(b'{')?;
        let mut items: Vec<(String, Json)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        self.ws();
        if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(Json::Obj(items));
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.ws();
            self.eat(b':')?;
            let val = self.value(depth + 1)?;
            if !seen.insert(key.clone()) {
                return Err(format!("duplicate key '{key}' before byte {}", self.i));
            }
            items.push((key, val));
            self.ws();
            match self.s.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(items));
                }
                _ => return self.err("expected ',' or '}'"),
            }
        }
    }
}

/// Parse one complete JSON document (trailing whitespace allowed, nothing else).
pub(crate) fn parse_json(bytes: &[u8]) -> std::result::Result<Json, String> {
    let mut p = JsonParser { s: bytes, i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != bytes.len() {
        return p.err("trailing characters after document");
    }
    Ok(v)
}

// ------------------------------------------------------------------------ reader
/// One validated tensor: absolute `[start, end)` byte range in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

impl TensorEntry {
    pub fn nbytes(&self) -> u64 {
        self.end - self.start
    }

    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// Borrowed, reference-counted window over one tensor. Outlives the reader.
#[derive(Clone)]
pub struct TensorView {
    map: Arc<MmapFile>,
    entry: TensorEntry,
}

impl TensorView {
    pub fn bytes(&self) -> &[u8] {
        &self.map.as_slice()[self.entry.start as usize..self.entry.end as usize]
    }

    pub fn name(&self) -> &str {
        &self.entry.name
    }

    pub fn dtype(&self) -> Dtype {
        self.entry.dtype
    }

    pub fn shape(&self) -> &[u64] {
        &self.entry.shape
    }

    pub fn nbytes(&self) -> u64 {
        self.entry.nbytes()
    }

    pub fn file_range(&self) -> (u64, u64) {
        (self.entry.start, self.entry.end)
    }

    pub fn mapping_ref_count(&self) -> usize {
        Arc::strong_count(&self.map)
    }

    /// Zero-copy `&[f32]` for an F32 tensor, or `None` (wrong dtype, big-endian
    /// host, or bytes not 4-aligned because the header was not padded).
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        if self.entry.dtype != Dtype::F32 || cfg!(target_endian = "big") {
            return None;
        }
        // SAFETY: every bit pattern is a valid f32; we need an empty prefix/suffix.
        let (pre, mid, post) = unsafe { self.bytes().align_to::<f32>() };
        if pre.is_empty() && post.is_empty() {
            Some(mid)
        } else {
            None
        }
    }

    /// Copying, endian-safe decode of an F32 tensor.
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        if self.entry.dtype != Dtype::F32 {
            return None;
        }
        Some(self.bytes().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

impl fmt::Debug for TensorView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorView").field("entry", &self.entry).finish()
    }
}

pub struct SafetensorsReader {
    map: Arc<MmapFile>,
    header_len: u64,
    data_start: u64,
    metadata: Vec<(String, String)>,
    tensors: Vec<TensorEntry>, // sorted by start offset
    index: HashMap<String, usize>,
}

impl SafetensorsReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_mapping(Arc::new(MmapFile::open(path)?))
    }

    pub fn from_mapping(map: Arc<MmapFile>) -> Result<Self> {
        let data = map.as_slice();
        if data.len() < 8 {
            return Err(ReaderError::TooShort { actual: data.len() });
        }
        let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap());
        if header_len > MAX_HEADER_BYTES {
            return Err(ReaderError::HeaderTooLarge { len: header_len, max: MAX_HEADER_BYTES });
        }
        let data_start = 8u64 + header_len;
        if data_start > data.len() as u64 {
            return Err(ReaderError::HeaderOutOfBounds { header_len, file_len: data.len() as u64 });
        }
        let header = &data[8..data_start as usize];
        let json = parse_json(header).map_err(ReaderError::InvalidJson)?;
        let Json::Obj(items) = &json else {
            return Err(ReaderError::InvalidHeader("top level must be an object".into()));
        };
        let data_len = data.len() as u64 - data_start;

        let mut metadata = Vec::new();
        let mut raw: Vec<(String, Dtype, Vec<u64>, u64, u64)> = Vec::new();
        for (name, val) in items {
            if name == "__metadata__" {
                let Json::Obj(kv) = val else {
                    return Err(ReaderError::InvalidHeader("__metadata__ must be an object".into()));
                };
                for (k, v) in kv {
                    let Json::Str(s) = v else {
                        return Err(ReaderError::InvalidHeader(format!("__metadata__ value for '{k}' must be a string")));
                    };
                    metadata.push((k.clone(), s.clone()));
                }
                continue;
            }
            let bad = |m: &str| ReaderError::InvalidHeader(format!("tensor '{name}': {m}"));
            let Json::Obj(_) = val else {
                return Err(bad("entry must be an object"));
            };
            let dtype_str = match val.get("dtype") {
                Some(Json::Str(s)) => s.as_str(),
                _ => return Err(bad("missing string 'dtype'")),
            };
            let dtype = Dtype::parse(dtype_str)
                .ok_or_else(|| ReaderError::UnknownDtype { tensor: name.clone(), dtype: dtype_str.to_string() })?;
            let shape = match val.get("shape") {
                Some(Json::Arr(dims)) => dims
                    .iter()
                    .map(|d| d.as_u64().ok_or_else(|| bad("shape must hold non-negative integers")))
                    .collect::<Result<Vec<u64>>>()?,
                _ => return Err(bad("missing array 'shape'")),
            };
            let (b, e) = match val.get("data_offsets") {
                Some(Json::Arr(o)) if o.len() == 2 => (
                    o[0].as_u64().ok_or_else(|| bad("data_offsets must be non-negative integers"))?,
                    o[1].as_u64().ok_or_else(|| bad("data_offsets must be non-negative integers"))?,
                ),
                _ => return Err(bad("'data_offsets' must be an array of two integers")),
            };
            if e < b {
                return Err(bad("data_offsets end is before begin"));
            }
            let numel = shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| ReaderError::Overflow { tensor: name.clone() })?;
            let expected = numel
                .checked_mul(dtype.size())
                .ok_or_else(|| ReaderError::Overflow { tensor: name.clone() })?;
            if e - b != expected {
                return Err(ReaderError::SizeMismatch { tensor: name.clone(), expected, actual: e - b });
            }
            raw.push((name.clone(), dtype, shape, b, e));
        }

        raw.sort_by(|a, b| (a.3, a.4).cmp(&(b.3, b.4)));
        let mut covered = 0u64;
        let mut tensors = Vec::with_capacity(raw.len());
        for (name, dtype, shape, b, e) in raw {
            if b < covered {
                return Err(ReaderError::Overlap { tensor: name });
            }
            if b > covered {
                return Err(ReaderError::Gap { tensor: name, expected_start: covered, actual_start: b });
            }
            covered = e;
            if covered > data_len {
                return Err(ReaderError::HeaderOutOfBounds { header_len, file_len: data.len() as u64 });
            }
            tensors.push(TensorEntry { name, dtype, shape, start: data_start + b, end: data_start + e });
        }
        if covered != data_len {
            return Err(ReaderError::TrailingBytes { covered, data_len });
        }
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { map, header_len, data_start, metadata, tensors, index })
    }

    pub fn header_len(&self) -> u64 {
        self.header_len
    }

    /// Absolute offset where tensor data begins (`8 + header_len`).
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Entries ordered by file offset.
    pub fn entries(&self) -> &[TensorEntry] {
        &self.tensors
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    pub fn entry(&self, name: &str) -> Result<&TensorEntry> {
        self.index
            .get(name)
            .map(|&i| &self.tensors[i])
            .ok_or_else(|| ReaderError::TensorNotFound(name.to_string()))
    }

    /// Borrowed bytes of `name`, pointing directly into the mapping.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.map.as_slice()[e.start as usize..e.end as usize])
    }

    pub fn view(&self, name: &str) -> Result<TensorView> {
        let entry = self.entry(name)?.clone();
        Ok(TensorView { map: Arc::clone(&self.map), entry })
    }

    pub fn mapping(&self) -> Arc<MmapFile> {
        Arc::clone(&self.map)
    }

    pub fn mapping_ref_count(&self) -> usize {
        Arc::strong_count(&self.map)
    }
}

impl fmt::Debug for SafetensorsReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafetensorsReader")
            .field("header_len", &self.header_len)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// Temp file removed on drop; declare BEFORE readers so the mapping goes first.
    struct TempFile(PathBuf);
    impl TempFile {
        fn new(bytes: &[u8]) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let p = std::env::temp_dir().join(format!("atlas061_{}_{}.safetensors", std::process::id(), n));
            std::fs::write(&p, bytes).unwrap();
            TempFile(p)
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Assemble a safetensors file from a raw header string and payload.
    fn file(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Header padded with spaces to an 8-byte multiple (as the reference writer does).
    fn padded(mut header: String) -> String {
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        header
    }

    fn two_tensor_bytes() -> Vec<u8> {
        let a = f32s(&[1.0, -2.5, 3.25, 0.0, 7.5, 1e-8]);
        let b = vec![1u8, 2, 3, 4];
        let header = padded(format!(
            r#"{{"__metadata__":{{"format":"pt"}},"a.weight":{{"dtype":"F32","shape":[2,3],"data_offsets":[0,{}]}},"b.bias":{{"dtype":"U8","shape":[4],"data_offsets":[{},{}]}}}}"#,
            a.len(),
            a.len(),
            a.len() + b.len()
        ));
        let mut payload = a;
        payload.extend(b);
        file(&header, &payload)
    }

    #[test]
    fn reads_tensors_bit_exact_with_metadata() {
        let tmp = TempFile::new(&two_tensor_bytes());
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert_eq!(r.tensor_count(), 2);
        assert_eq!(r.metadata(), &[("format".to_string(), "pt".to_string())]);
        assert_eq!(r.data_start() % 8, 0);
        assert_eq!(r.tensor_bytes("a.weight").unwrap(), &f32s(&[1.0, -2.5, 3.25, 0.0, 7.5, 1e-8])[..]);
        assert_eq!(r.tensor_bytes("b.bias").unwrap(), &[1u8, 2, 3, 4]);
        let e = r.entry("a.weight").unwrap();
        assert_eq!((e.dtype, e.shape.clone(), e.numel(), e.nbytes()), (Dtype::F32, vec![2, 3], 6, 24));
    }

    #[test]
    fn slices_point_into_the_mapping_not_a_copy() {
        let tmp = TempFile::new(&two_tensor_bytes());
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        let base = r.mapping().as_slice().as_ptr() as usize;
        for e in r.entries() {
            assert_eq!(r.tensor_bytes(&e.name).unwrap().as_ptr() as usize, base + e.start as usize);
        }
    }

    #[test]
    fn view_is_reference_counted_and_outlives_reader() {
        let tmp = TempFile::new(&two_tensor_bytes());
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert_eq!(r.mapping_ref_count(), 1);
        let v = r.view("a.weight").unwrap();
        let v2 = v.clone();
        assert_eq!(r.mapping_ref_count(), 3);
        drop(v2);
        drop(r);
        assert_eq!(v.mapping_ref_count(), 1);
        assert_eq!(v.to_f32_vec().unwrap(), vec![1.0, -2.5, 3.25, 0.0, 7.5, 1e-8]);
        assert_eq!(v.as_f32_slice().unwrap().len(), 6);
        assert!(v.dtype() == Dtype::F32 && v.shape() == [2, 3] && v.nbytes() == 24 && v.name() == "a.weight");
    }

    #[test]
    fn f32_accessors_reject_other_dtypes() {
        let tmp = TempFile::new(&two_tensor_bytes());
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        let v = r.view("b.bias").unwrap();
        assert!(v.as_f32_slice().is_none() && v.to_f32_vec().is_none());
    }

    #[test]
    fn unpadded_header_can_be_misaligned_but_to_f32_vec_still_works() {
        let a = f32s(&[4.0, 5.0]);
        let header = format!(r#"{{"x":{{"dtype":"F32","shape":[2],"data_offsets":[0,{}]}}}}"#, a.len());
        let mut bytes = file(&header, &a);
        // Force a 1-byte-odd header length so the payload cannot be 4-aligned in the mapping.
        if (8 + header.len()) % 4 == 0 {
            let header = format!(r#"{{"x":{{"dtype":"F32","shape":[2],"data_offsets":[0,{}]}} }}"#, a.len());
            bytes = file(&header, &a);
        }
        let tmp = TempFile::new(&bytes);
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        let v = r.view("x").unwrap();
        assert_eq!(v.to_f32_vec().unwrap(), vec![4.0, 5.0]);
        if (r.data_start() % 4) != 0 {
            assert!(v.as_f32_slice().is_none(), "misaligned bytes must not be cast to &[f32]");
        }
    }

    #[test]
    fn all_dtype_sizes_validate_against_shape() {
        for (name, size) in [("F64", 8u64), ("F32", 4), ("F16", 2), ("BF16", 2), ("I64", 8), ("I32", 4), ("I16", 2),
                             ("I8", 1), ("U64", 8), ("U32", 4), ("U16", 2), ("U8", 1), ("BOOL", 1),
                             ("F8_E4M3", 1), ("F8_E5M2", 1)] {
            let n = 3 * size;
            let header = format!(r#"{{"t":{{"dtype":"{name}","shape":[3],"data_offsets":[0,{n}]}}}}"#);
            let tmp = TempFile::new(&file(&header, &vec![7u8; n as usize]));
            let r = SafetensorsReader::open(&tmp.0).unwrap_or_else(|e| panic!("{name}: {e}"));
            let e = r.entry("t").unwrap();
            assert_eq!((e.dtype.name(), e.dtype.size(), e.nbytes()), (name, size, n));
            assert_eq!(Dtype::parse(name), Some(e.dtype));
        }
    }

    #[test]
    fn scalar_and_zero_size_tensors() {
        let header = r#"{"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"z":{"dtype":"F32","shape":[0,5],"data_offsets":[4,4]}}"#;
        let tmp = TempFile::new(&file(header, &f32s(&[9.5])));
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert_eq!(r.view("s").unwrap().to_f32_vec().unwrap(), vec![9.5]);
        assert_eq!(r.tensor_bytes("z").unwrap().len(), 0);
        assert_eq!(r.entry("z").unwrap().numel(), 0);
    }

    #[test]
    fn empty_model_is_valid() {
        let tmp = TempFile::new(&file("{}", &[]));
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert_eq!(r.tensor_count(), 0);
        assert_eq!(r.tensor_names().count(), 0);
    }

    #[test]
    fn offsets_given_out_of_order_in_json_are_sorted_by_offset() {
        let header = r#"{"second":{"dtype":"U8","shape":[2],"data_offsets":[2,4]},"first":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
        let tmp = TempFile::new(&file(header, &[1, 2, 3, 4]));
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert_eq!(r.tensor_names().collect::<Vec<_>>(), vec!["first", "second"]);
        assert_eq!(r.tensor_bytes("second").unwrap(), &[3u8, 4]);
    }

    #[test]
    fn unicode_names_and_escapes_decode() {
        let header = "{\"caf\u{e9}\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\
                      \"\\u00fcn\\u00ef\\ud83d\\ude00\\n\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}";
        let tmp = TempFile::new(&file(header, &[10, 20]));
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert_eq!(r.tensor_bytes("caf\u{e9}").unwrap(), &[10u8]);
        assert_eq!(r.tensor_bytes("\u{fc}n\u{ef}\u{1f600}\n").unwrap(), &[20u8]);
    }

    fn err_of(bytes: &[u8]) -> ReaderError {
        let tmp = TempFile::new(bytes);
        SafetensorsReader::open(&tmp.0).expect_err("file should be rejected")
    }

    #[test]
    fn too_short_and_oversized_headers_rejected() {
        assert!(matches!(err_of(&[]), ReaderError::TooShort { actual: 0 }));
        assert!(matches!(err_of(&[1, 2, 3]), ReaderError::TooShort { actual: 3 }));
        let mut huge = (MAX_HEADER_BYTES + 1).to_le_bytes().to_vec();
        huge.extend_from_slice(b"{}");
        assert!(matches!(err_of(&huge), ReaderError::HeaderTooLarge { .. }));
        let mut lying = 1000u64.to_le_bytes().to_vec();
        lying.extend_from_slice(b"{}");
        assert!(matches!(err_of(&lying), ReaderError::HeaderOutOfBounds { header_len: 1000, .. }));
        let mut max = u64::MAX.to_le_bytes().to_vec();
        max.push(b'{');
        assert!(matches!(err_of(&max), ReaderError::HeaderTooLarge { .. }));
    }

    #[test]
    fn malformed_json_rejected_with_a_position() {
        for bad in ["{", "[]", "{\"a\":}", "{\"a\":1,}", "{} x", "{\"a\" 1}", "", "{\"a\":\"\u{1}\"}", "{\"a\":01}"] {
            let e = err_of(&file(bad, &[]));
            assert!(matches!(e, ReaderError::InvalidJson(_) | ReaderError::InvalidHeader(_)), "{bad:?} -> {e}");
        }
        if let ReaderError::InvalidJson(m) = err_of(&file("{\"a\" 1}", &[])) {
            assert!(m.contains("byte"), "position missing: {m}");
        } else {
            panic!("expected InvalidJson");
        }
    }

    #[test]
    fn duplicate_keys_rejected() {
        let h = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
        assert!(matches!(err_of(&file(h, &[1, 2])), ReaderError::InvalidJson(m) if m.contains("duplicate key 'a'")));
    }

    #[test]
    fn excessive_nesting_rejected() {
        let deep = format!("{}1{}", "[".repeat(40), "]".repeat(40));
        assert!(matches!(err_of(&file(&format!("{{\"__metadata__\":{deep}}}"), &[])), ReaderError::InvalidJson(_)));
    }

    #[test]
    fn structural_header_errors() {
        let cases = [
            (r#"{"t":5}"#, "entry must be an object"),
            (r#"{"t":{"shape":[1],"data_offsets":[0,1]}}"#, "dtype"),
            (r#"{"t":{"dtype":"U8","data_offsets":[0,1]}}"#, "shape"),
            (r#"{"t":{"dtype":"U8","shape":[1]}}"#, "data_offsets"),
            (r#"{"t":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#, "non-negative"),
            (r#"{"t":{"dtype":"U8","shape":[1.5],"data_offsets":[0,1]}}"#, "non-negative"),
            (r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#, "two integers"),
            (r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[1,0]}}"#, "before begin"),
            (r#"{"__metadata__":{"k":1}}"#, "must be a string"),
            (r#"{"__metadata__":[]}"#, "must be an object"),
        ];
        for (h, needle) in cases {
            match err_of(&file(h, &[0])) {
                ReaderError::InvalidHeader(m) => assert!(m.contains(needle), "{h}: {m}"),
                other => panic!("{h}: unexpected {other}"),
            }
        }
        assert!(matches!(err_of(&file("[1]", &[])), ReaderError::InvalidHeader(_)));
    }

    #[test]
    fn unknown_dtype_rejected() {
        let h = r#"{"t":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(err_of(&file(h, &[0])), ReaderError::UnknownDtype { dtype, .. } if dtype == "F4"));
    }

    #[test]
    fn size_mismatch_and_overflow_rejected() {
        let h = r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,7]}}"#;
        assert!(matches!(err_of(&file(h, &[0; 7])), ReaderError::SizeMismatch { expected: 8, actual: 7, .. }));
        let h = r#"{"t":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}}"#;
        assert!(matches!(err_of(&file(h, &[])), ReaderError::Overflow { .. }));
        let h = r#"{"t":{"dtype":"U64","shape":[2305843009213693952],"data_offsets":[0,0]}}"#;
        assert!(matches!(err_of(&file(h, &[])), ReaderError::Overflow { .. }));
    }

    #[test]
    fn gaps_overlaps_and_trailing_bytes_rejected() {
        let gap = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#;
        assert!(matches!(err_of(&file(gap, &[0, 0, 0])), ReaderError::Gap { tensor, expected_start: 1, actual_start: 2 } if tensor == "b"));
        let lead = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
        assert!(matches!(err_of(&file(lead, &[0, 0])), ReaderError::Gap { expected_start: 0, actual_start: 1, .. }));
        let overlap = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#;
        assert!(matches!(err_of(&file(overlap, &[0, 0, 0])), ReaderError::Overlap { .. }));
        let tail = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(err_of(&file(tail, &[0, 0, 0])), ReaderError::TrailingBytes { covered: 1, data_len: 3 }));
    }

    #[test]
    fn data_cut_short_is_rejected() {
        let mut bytes = two_tensor_bytes();
        bytes.truncate(bytes.len() - 2);
        assert!(matches!(err_of(&bytes), ReaderError::HeaderOutOfBounds { .. }));
    }

    #[test]
    fn unknown_tensor_and_missing_file_are_errors() {
        let tmp = TempFile::new(&two_tensor_bytes());
        let r = SafetensorsReader::open(&tmp.0).unwrap();
        assert!(matches!(r.tensor_bytes("nope"), Err(ReaderError::TensorNotFound(n)) if n == "nope"));
        assert!(matches!(r.view("nope"), Err(ReaderError::TensorNotFound(_))));
        let missing = std::env::temp_dir().join("atlas061_definitely_missing.safetensors");
        assert!(matches!(SafetensorsReader::open(&missing), Err(ReaderError::Io(_))));
    }

    #[test]
    fn json_parser_numbers_and_literals() {
        assert_eq!(parse_json(b" [1, -2.5e3, true, false, null, \"x\"] ").unwrap(),
                   Json::Arr(vec![Json::Num("1".into()), Json::Num("-2.5e3".into()), Json::Bool(true),
                                  Json::Bool(false), Json::Null, Json::Str("x".into())]));
        assert_eq!(Json::Num("18446744073709551615".into()).as_u64(), Some(u64::MAX));
        assert_eq!(Json::Num("18446744073709551616".into()).as_u64(), None);
        assert_eq!(Json::Num("-1".into()).as_u64(), None);
        assert_eq!(Json::Num("1e2".into()).as_u64(), None);
        assert!(parse_json(b"tru").is_err() && parse_json(b"-").is_err() && parse_json(b"1.").is_err());
        assert!(parse_json(b"\"\\ud800\"").is_err(), "lone surrogate must be rejected");
    }

    // ---------------------------------------------------------------- golden fixtures
    fn fixtures() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("fixtures").join("golden_llama_tiny")
    }

    #[test]
    fn golden_single_file_matches_gguf_reference_with_zero_error() {
        let st = SafetensorsReader::open(fixtures().join("single_safetensors").join("model.safetensors")).unwrap();
        let gg = crate::gguf::reader::GgufReader::open(fixtures().join("model_f32.gguf")).unwrap();
        assert_eq!((st.tensor_count(), gg.tensor_count()), (21, 21));
        let mut floats = 0usize;
        let mut max_abs_err = 0.0f64;
        for e in st.entries() {
            assert_eq!(e.dtype, Dtype::F32, "{}", e.name);
            let sv = st.view(&e.name).unwrap();
            let gv = gg.view(&e.name).unwrap();
            assert_eq!(sv.bytes(), gv.bytes(), "{} differs from the GGUF export of the same PyTorch weights", e.name);
            let (a, b) = (sv.as_f32_slice().expect("padded header keeps f32 aligned"), gv.as_f32_slice().unwrap());
            for (x, y) in a.iter().zip(b) {
                max_abs_err = max_abs_err.max((f64::from(*x) - f64::from(*y)).abs());
                assert_eq!(x.to_bits(), y.to_bits());
            }
            floats += a.len();
        }
        assert!(floats > 10_000);
        assert_eq!(max_abs_err, 0.0);
    }

    #[test]
    fn golden_views_borrow_straight_from_the_mapping() {
        let st = SafetensorsReader::open(fixtures().join("single_safetensors").join("model.safetensors")).unwrap();
        let base = st.mapping().as_slice().as_ptr() as usize;
        for e in st.entries() {
            assert_eq!(st.tensor_bytes(&e.name).unwrap().as_ptr() as usize, base + e.start as usize);
        }
    }

    #[test]
    fn golden_sharded_files_equal_the_single_file_tensor_for_tensor() {
        let dir = fixtures().join("sharded_safetensors");
        let single = SafetensorsReader::open(fixtures().join("single_safetensors").join("model.safetensors")).unwrap();
        let index = parse_json(&std::fs::read(dir.join("model.safetensors.index.json")).unwrap()).unwrap();
        let Json::Obj(map) = index.get("weight_map").expect("weight_map") else { panic!("weight_map not an object") };
        let mut shards: HashMap<String, SafetensorsReader> = HashMap::new();
        for (_, f) in map {
            let Json::Str(f) = f else { panic!("shard name must be a string") };
            shards.entry(f.clone()).or_insert_with(|| SafetensorsReader::open(dir.join(f)).unwrap());
        }
        assert_eq!(shards.len(), 2);
        assert_eq!(map.len(), single.tensor_count());
        for (name, f) in map {
            let Json::Str(f) = f else { unreachable!() };
            assert_eq!(shards[f].tensor_bytes(name).unwrap(), single.tensor_bytes(name).unwrap(), "{name} in {f}");
        }
        let shard_total: usize = shards.values().map(|s| s.tensor_count()).sum();
        assert_eq!(shard_total, single.tensor_count());
    }

    #[test]
    fn golden_corrupt_header_is_rejected() {
        let p = fixtures().join("corrupt").join("bad_header.safetensors");
        assert!(SafetensorsReader::open(p).is_err());
    }

    /// Reads `ATLAS_TORCH_REF`, a dump written by PyTorch (`safetensors.torch.load_file`)
    /// in the python acceptance wrapper: repeated `u32 name_len | name | u64 nbytes | bytes`.
    /// Prints `TORCH_REF_COMPARED=<n>` so the wrapper can prove the comparison ran.
    #[test]
    fn torch_reference_dump_matches_with_zero_error_when_provided() {
        let Ok(path) = std::env::var("ATLAS_TORCH_REF") else {
            println!("TORCH_REF_COMPARED=0 (ATLAS_TORCH_REF not set; run via test_cargo_atlas_061.py)");
            return;
        };
        let dump = std::fs::read(&path).expect("read torch reference dump");
        let st = SafetensorsReader::open(fixtures().join("single_safetensors").join("model.safetensors")).unwrap();
        let (mut pos, mut compared, mut floats) = (0usize, 0usize, 0usize);
        while pos < dump.len() {
            let nlen = u32::from_le_bytes(dump[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let name = std::str::from_utf8(&dump[pos..pos + nlen]).unwrap().to_string();
            pos += nlen;
            let nbytes = u64::from_le_bytes(dump[pos..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            let reference = &dump[pos..pos + nbytes];
            pos += nbytes;
            let got = st.tensor_bytes(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(got, reference, "{name} differs from PyTorch");
            for (g, w) in got.chunks_exact(4).zip(reference.chunks_exact(4)) {
                let (g, w) = (f32::from_le_bytes(g.try_into().unwrap()), f32::from_le_bytes(w.try_into().unwrap()));
                assert_eq!((f64::from(g) - f64::from(w)).abs(), 0.0, "{name}");
                floats += 1;
            }
            compared += 1;
        }
        assert_eq!(compared, st.tensor_count(), "reference dump must cover every tensor");
        println!("TORCH_REF_COMPARED={compared} FLOATS={floats} MAX_ABS_ERR=0.0");
    }
}
