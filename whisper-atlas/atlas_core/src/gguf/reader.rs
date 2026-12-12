//! Zero-copy GGUF tensor reader (ATLAS-044).
//!
//! `GgufReader` maps a `.gguf` file read-only (see [`crate::mmap_file::MmapFile`]),
//! parses the header, metadata and tensor-info table, validates every tensor
//! byte range (alignment, overflow, bounds, overlap) and then hands out
//! **borrowed `&[u8]` slices that point straight into the mapping** - no tensor
//! byte is ever copied.
//!
//! The mapping is held behind an `Arc`, so a [`TensorView`] owns a clone of
//! the handle: a view stays valid after the reader that produced it is
//! dropped, and the file is unmapped only when the last handle goes away.
//!
//! Layout handled (GGUF v2 and v3, little endian):
//! `magic "GGUF" | version u32 | tensor_count | kv_count | kv pairs |
//! tensor infos (name, n_dims u32, dims u64*n, ggml_type u32, offset u64) |
//! padding to alignment | tensor data`. Alignment comes from
//! `general.alignment` (default 32, must be a power of two) and every tensor
//! offset is relative to the aligned data start.

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;

use super::header::{GGUF_MAGIC, MAX_KV_COUNT, MAX_TENSOR_COUNT};
use super::metadata::{decode_metadata_at, Cursor, GgufMetadataError, MetadataSection, GGUF_V2, GGUF_V3};
use super::tensors::{validate_tensor_ranges, RawTensorInfo, TensorValidationError, ValidatedRange};
use crate::mmap_file::MmapFile;

/// GGML dtype id of 32-bit floats.
pub const GGML_TYPE_F32: u32 = 0;
/// Default tensor-data alignment when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Upper bound on tensor rank accepted from a file (ggml uses 4).
pub const MAX_TENSOR_DIMS: u32 = 8;

#[derive(Debug)]
pub enum ReaderError {
    Io(io::Error),
    /// File too short to hold `needed` bytes at the start.
    Truncated { needed: usize, actual: usize },
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    /// A header count above the sanity limit.
    CountLimit { field: &'static str, value: u64, max: u64 },
    Metadata(GgufMetadataError),
    /// A tensor-info field was malformed (rank too large, bad table, ...).
    TensorTable(String),
    /// `general.alignment` is zero, not a power of two, or not an integer.
    BadAlignment(u64),
    DuplicateTensor(String),
    Validation(TensorValidationError),
    TensorNotFound(String),
}

impl fmt::Display for ReaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReaderError::Io(e) => write!(f, "io error: {e}"),
            ReaderError::Truncated { needed, actual } => {
                write!(f, "truncated gguf: need {needed} bytes, file has {actual}")
            }
            ReaderError::BadMagic(m) => write!(f, "bad gguf magic {m:?}"),
            ReaderError::UnsupportedVersion(v) => write!(f, "unsupported gguf version {v}"),
            ReaderError::CountLimit { field, value, max } => {
                write!(f, "{field} {value} exceeds sanity limit {max}")
            }
            ReaderError::Metadata(e) => write!(f, "metadata error: {e}"),
            ReaderError::TensorTable(msg) => write!(f, "tensor table error: {msg}"),
            ReaderError::BadAlignment(a) => write!(f, "invalid general.alignment {a}"),
            ReaderError::DuplicateTensor(n) => write!(f, "duplicate tensor name '{n}'"),
            ReaderError::Validation(e) => write!(f, "tensor validation error: {e}"),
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
impl From<GgufMetadataError> for ReaderError {
    fn from(e: GgufMetadataError) -> Self {
        ReaderError::Metadata(e)
    }
}
impl From<TensorValidationError> for ReaderError {
    fn from(e: TensorValidationError) -> Self {
        ReaderError::Validation(e)
    }
}

pub type Result<T> = std::result::Result<T, ReaderError>;

/// A parsed tensor-table row plus its validated absolute byte range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub info: RawTensorInfo,
    pub range: ValidatedRange,
}

/// A borrowed, reference-counted window over one tensor's bytes.
///
/// Holds an `Arc` clone of the mapping, so it can outlive the `GgufReader`.
#[derive(Clone)]
pub struct TensorView {
    map: Arc<MmapFile>,
    entry: TensorEntry,
}

impl TensorView {
    /// The tensor bytes, borrowed directly from the memory mapping.
    pub fn bytes(&self) -> &[u8] {
        &self.map.as_slice()[self.entry.range.start as usize..self.entry.range.end as usize]
    }

    pub fn name(&self) -> &str {
        &self.entry.info.name
    }

    /// Dimensions exactly as stored in the file.
    pub fn shape(&self) -> &[u64] {
        &self.entry.info.shape
    }

    pub fn ggml_type(&self) -> u32 {
        self.entry.info.ggml_type
    }

    pub fn nbytes(&self) -> u64 {
        self.entry.range.nbytes
    }

    /// Absolute `[start, end)` offsets in the file.
    pub fn file_range(&self) -> (u64, u64) {
        (self.entry.range.start, self.entry.range.end)
    }

    /// Number of live handles to the underlying mapping (reader + views).
    pub fn mapping_ref_count(&self) -> usize {
        Arc::strong_count(&self.map)
    }

    /// Zero-copy `&[f32]` over an F32 tensor. Returns `None` when the dtype is
    /// not F32, the host is big-endian, or the bytes are not 4-aligned in
    /// memory (callers can fall back to [`TensorView::to_f32_vec`]).
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        if self.ggml_type() != GGML_TYPE_F32 || cfg!(target_endian = "big") {
            return None;
        }
        // SAFETY: every bit pattern is a valid f32; align_to only yields the
        // aligned middle part and we require empty prefix/suffix.
        let (pre, mid, post) = unsafe { self.bytes().align_to::<f32>() };
        if pre.is_empty() && post.is_empty() {
            Some(mid)
        } else {
            None
        }
    }

    /// Copying decode of an F32 tensor (always works, endian-safe).
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        if self.ggml_type() != GGML_TYPE_F32 {
            return None;
        }
        Some(
            self.bytes()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }
}

impl fmt::Debug for TensorView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorView").field("entry", &self.entry).finish()
    }
}

/// Memory-mapped GGUF file with a validated tensor index.
pub struct GgufReader {
    map: Arc<MmapFile>,
    version: u32,
    alignment: u64,
    data_start: u64,
    metadata: MetadataSection,
    tensors: Vec<TensorEntry>,
    index: HashMap<String, usize>,
}

impl GgufReader {
    /// Map `path` read-only and parse + validate the container.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let map = Arc::new(MmapFile::open(path)?);
        Self::from_mapping(map)
    }

    /// Build a reader over an existing shared mapping.
    pub fn from_mapping(map: Arc<MmapFile>) -> Result<Self> {
        let data = map.as_slice();
        if data.len() < 8 {
            return Err(ReaderError::Truncated { needed: 8, actual: data.len() });
        }
        let magic: [u8; 4] = [data[0], data[1], data[2], data[3]];
        if magic != GGUF_MAGIC {
            return Err(ReaderError::BadMagic(magic));
        }
        let mut head = Cursor::new(&data[4..]);
        let version = head.read_u32()?;
        if version != GGUF_V2 && version != GGUF_V3 {
            return Err(ReaderError::UnsupportedVersion(version));
        }
        let tensor_count = head.read_length(version)?;
        if tensor_count > MAX_TENSOR_COUNT {
            return Err(ReaderError::CountLimit { field: "tensor_count", value: tensor_count, max: MAX_TENSOR_COUNT });
        }
        let kv_offset = 4 + head.position();
        // The kv count is the first field decode_metadata_at reads; peek to apply the limit.
        let kv_count = Cursor::new(&data[kv_offset..]).read_length(version)?;
        if kv_count > MAX_KV_COUNT {
            return Err(ReaderError::CountLimit { field: "kv_count", value: kv_count, max: MAX_KV_COUNT });
        }
        let metadata = decode_metadata_at(data, kv_offset, version)?;
        let table_offset = kv_offset + metadata.consumed;

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => v.as_u64().ok_or(ReaderError::BadAlignment(0))?,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ReaderError::BadAlignment(alignment));
        }

        let mut cur = Cursor::new(&data[table_offset.min(data.len())..]);
        let mut raw: Vec<RawTensorInfo> = Vec::new();
        raw.try_reserve(tensor_count.min(4096) as usize)
            .map_err(|_| ReaderError::TensorTable("cannot reserve tensor table".into()))?;
        let mut index: HashMap<String, usize> = HashMap::new();
        for i in 0..tensor_count {
            let name = cur.read_string(version)?;
            let n_dims = cur.read_u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(ReaderError::TensorTable(format!("tensor '{name}' has {n_dims} dims (max {MAX_TENSOR_DIMS})")));
            }
            let mut shape = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                shape.push(cur.read_u64()?);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            if index.insert(name.clone(), i as usize).is_some() {
                return Err(ReaderError::DuplicateTensor(name));
            }
            raw.push(RawTensorInfo { name, shape, ggml_type, offset });
        }
        let header_end = (table_offset + cur.position()) as u64;
        let ranges = validate_tensor_ranges(&raw, header_end, alignment, data.len() as u64)?;
        let data_start = super::tensors::compute_data_start(header_end, alignment)?;
        let tensors = raw
            .into_iter()
            .zip(ranges)
            .map(|(info, range)| TensorEntry { info, range })
            .collect();
        Ok(Self { map, version, alignment, data_start, metadata, tensors, index })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Absolute offset of the aligned tensor data section.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn metadata(&self) -> &MetadataSection {
        &self.metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Entries in file order.
    pub fn entries(&self) -> &[TensorEntry] {
        &self.tensors
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.info.name.as_str())
    }

    pub fn entry(&self, name: &str) -> Result<&TensorEntry> {
        self.index
            .get(name)
            .map(|&i| &self.tensors[i])
            .ok_or_else(|| ReaderError::TensorNotFound(name.to_string()))
    }

    /// Borrowed bytes of tensor `name`, pointing directly into the mapping.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.map.as_slice()[e.range.start as usize..e.range.end as usize])
    }

    /// Reference-counted view that can outlive this reader.
    pub fn view(&self, name: &str) -> Result<TensorView> {
        let entry = self.entry(name)?.clone();
        Ok(TensorView { map: Arc::clone(&self.map), entry })
    }

    /// Shared handle to the whole mapping.
    pub fn mapping(&self) -> Arc<MmapFile> {
        Arc::clone(&self.map)
    }

    /// Live handles to the mapping (reader + outstanding views/handles).
    pub fn mapping_ref_count(&self) -> usize {
        Arc::strong_count(&self.map)
    }
}

impl fmt::Debug for GgufReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufReader")
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("data_start", &self.data_start)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

/// ATLAS-045: everything in the GGUF header region (magic through the
/// tensor-info table) WITHOUT touching tensor data pages: no mmap, no
/// range validation against file length - just enough bytes to answer
/// "what is in this file, and where would its data start?".
#[derive(Debug, Clone)]
pub struct MetadataOnlyHeader {
    pub version: u32,
    pub alignment: u64,
    /// Absolute byte offset of the tensor data section (aligned).
    pub data_start: u64,
    /// Bytes consumed by magic + header + KVs + tensor table.
    pub header_len: usize,
    pub metadata: MetadataSection,
    pub tensors: Vec<RawTensorInfo>,
}

impl MetadataOnlyHeader {
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    pub fn get(&self, name: &str) -> Option<&RawTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn parse_metadata_only(data: &[u8]) -> Result<MetadataOnlyHeader> {
    if data.len() < 8 {
        return Err(ReaderError::Truncated { needed: 8, actual: data.len() });
    }
    let magic: [u8; 4] = [data[0], data[1], data[2], data[3]];
    if magic != GGUF_MAGIC {
        return Err(ReaderError::BadMagic(magic));
    }
    let mut head = Cursor::new(&data[4..]);
    let version = head.read_u32()?;
    if version != GGUF_V2 && version != GGUF_V3 {
        return Err(ReaderError::UnsupportedVersion(version));
    }
    let tensor_count = head.read_length(version)?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(ReaderError::CountLimit { field: "tensor_count", value: tensor_count, max: MAX_TENSOR_COUNT });
    }
    let kv_offset = 4 + head.position();
    let kv_count = Cursor::new(&data[kv_offset.min(data.len())..]).read_length(version)?;
    if kv_count > MAX_KV_COUNT {
        return Err(ReaderError::CountLimit { field: "kv_count", value: kv_count, max: MAX_KV_COUNT });
    }
    let metadata = decode_metadata_at(data, kv_offset, version)?;
    let table_offset = kv_offset + metadata.consumed;

    let alignment = match metadata.get("general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some(v) => v.as_u64().ok_or(ReaderError::BadAlignment(0))?,
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(ReaderError::BadAlignment(alignment));
    }

    let mut cur = Cursor::new(&data[table_offset.min(data.len())..]);
    let mut tensors: Vec<RawTensorInfo> = Vec::new();
    tensors
        .try_reserve(tensor_count.min(4096) as usize)
        .map_err(|_| ReaderError::TensorTable("cannot reserve tensor table".into()))?;
    for _ in 0..tensor_count {
        let name = cur.read_string(version)?;
        let n_dims = cur.read_u32()?;
        if n_dims > MAX_TENSOR_DIMS {
            return Err(ReaderError::TensorTable(format!("tensor '{name}' has {n_dims} dims (max {MAX_TENSOR_DIMS})")));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(cur.read_u64()?);
        }
        let ggml_type = cur.read_u32()?;
        let offset = cur.read_u64()?;
        if tensors.iter().any(|t| t.name == name) {
            return Err(ReaderError::DuplicateTensor(name));
        }
        tensors.push(RawTensorInfo { name, shape, ggml_type, offset });
    }
    let header_len = table_offset + cur.position();
    let data_start = super::tensors::compute_data_start(header_len as u64, alignment)?;
    Ok(MetadataOnlyHeader { version, alignment, data_start, header_len, metadata, tensors })
}

fn metadata_only_needs_more(err: &ReaderError) -> bool {
    matches!(
        err,
        ReaderError::Truncated { .. }
            | ReaderError::Metadata(GgufMetadataError::Truncated { .. } | GgufMetadataError::LengthOverflow { .. })
    )
}

/// ATLAS-045: parse header + KVs + tensor table from `path` reading only
/// the header region (4 KiB buffered chunks, stopping as soon as the
/// table is complete). Tensor data pages are never read - a file
/// consisting of exactly its header bytes opens successfully. Header
/// sanity limits from the full reader apply unchanged.
pub fn open_metadata_only(path: impl AsRef<Path>) -> Result<MetadataOnlyHeader> {
    use std::io::{BufRead, BufReader};

    const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::with_capacity(4096, file);
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match parse_metadata_only(&buf) {
            Ok(header) => return Ok(header),
            Err(err) => {
                if !metadata_only_needs_more(&err) {
                    return Err(err);
                }
                if buf.len() > MAX_HEADER_BYTES {
                    return Err(ReaderError::TensorTable(format!(
                        "header exceeds {MAX_HEADER_BYTES} bytes without completing"
                    )));
                }
                let chunk_len = {
                    let chunk = reader.fill_buf()?;
                    if chunk.is_empty() {
                        // EOF with an incomplete header: surface the parse error.
                        return Err(err);
                    }
                    buf.extend_from_slice(chunk);
                    chunk.len()
                };
                reader.consume(chunk_len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// Temp file removed on drop. Declare it BEFORE any reader so the mapping
    /// is released first (Windows cannot delete a mapped file).
    struct TempGguf(PathBuf);
    impl TempGguf {
        fn new(bytes: &[u8]) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let p = std::env::temp_dir().join(format!("atlas044_{}_{}.gguf", std::process::id(), n));
            std::fs::write(&p, bytes).unwrap();
            TempGguf(p)
        }
    }
    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn put_str(out: &mut Vec<u8>, version: u32, s: &str) {
        if version == 2 {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        } else {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        }
        out.extend_from_slice(s.as_bytes());
    }

    fn put_len(out: &mut Vec<u8>, version: u32, n: u64) {
        if version == 2 {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        } else {
            out.extend_from_slice(&n.to_le_bytes());
        }
    }

    struct T<'a> {
        name: &'a str,
        shape: Vec<u64>,
        ty: u32,
        data: Vec<u8>,
    }

    /// Build a spec-conformant GGUF; tensor data is aligned to `align`.
    fn build(version: u32, align_kv: Option<u32>, align: u64, tensors: &[T]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&version.to_le_bytes());
        put_len(&mut out, version, tensors.len() as u64);
        let mut kvs = 1u64; // general.architecture
        if align_kv.is_some() {
            kvs += 1;
        }
        put_len(&mut out, version, kvs);
        put_str(&mut out, version, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut out, version, "llama");
        if let Some(a) = align_kv {
            put_str(&mut out, version, "general.alignment");
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        let mut offsets = Vec::new();
        let mut cursor = 0u64;
        for t in tensors {
            let aligned = (cursor + align - 1) / align * align;
            offsets.push(aligned);
            cursor = aligned + t.data.len() as u64;
        }
        for (t, off) in tensors.iter().zip(&offsets) {
            put_str(&mut out, version, t.name);
            out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for d in &t.shape {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() as u64 % align != 0 {
            out.push(0);
        }
        let base = out.len() as u64;
        for (t, off) in tensors.iter().zip(&offsets) {
            while (out.len() as u64) < base + off {
                out.push(0);
            }
            out.extend_from_slice(&t.data);
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn two_tensor_file(version: u32) -> Vec<u8> {
        build(
            version,
            Some(32),
            32,
            &[
                T { name: "a.weight", shape: vec![2, 3], ty: 0, data: f32_bytes(&[1.0, -2.5, 3.25, 0.0, 7.5, 1e-8]) },
                T { name: "b.bias", shape: vec![4], ty: 24, data: vec![1, 2, 3, 4] },
            ],
        )
    }

    #[test]
    fn reads_v3_tensors_bit_exact() {
        let tmp = TempGguf::new(&two_tensor_file(3));
        let r = GgufReader::open(&tmp.0).unwrap();
        assert_eq!(r.version(), 3);
        assert_eq!(r.tensor_count(), 2);
        assert_eq!(r.alignment(), 32);
        assert_eq!(r.data_start() % 32, 0);
        assert_eq!(r.tensor_bytes("a.weight").unwrap(), &f32_bytes(&[1.0, -2.5, 3.25, 0.0, 7.5, 1e-8])[..]);
        assert_eq!(r.tensor_bytes("b.bias").unwrap(), &[1u8, 2, 3, 4]);
        assert_eq!(r.metadata().get("general.architecture").unwrap().as_str(), Some("llama"));
    }

    #[test]
    fn reads_v2_layout_with_u32_lengths() {
        let tmp = TempGguf::new(&two_tensor_file(2));
        let r = GgufReader::open(&tmp.0).unwrap();
        assert_eq!(r.version(), 2);
        assert_eq!(r.tensor_bytes("b.bias").unwrap(), &[1u8, 2, 3, 4]);
    }

    #[test]
    fn slices_point_into_the_mapping_not_a_copy() {
        let tmp = TempGguf::new(&two_tensor_file(3));
        let r = GgufReader::open(&tmp.0).unwrap();
        let base = r.mapping().as_slice().as_ptr() as usize;
        for e in r.entries() {
            let p = r.tensor_bytes(&e.info.name).unwrap().as_ptr() as usize;
            assert_eq!(p, base + e.range.start as usize, "{} is not a view into the mapping", e.info.name);
        }
        let v = r.view("a.weight").unwrap();
        assert_eq!(v.bytes().as_ptr() as usize, base + v.file_range().0 as usize);
    }

    #[test]
    fn view_is_reference_counted_and_outlives_reader() {
        let tmp = TempGguf::new(&two_tensor_file(3));
        let r = GgufReader::open(&tmp.0).unwrap();
        assert_eq!(r.mapping_ref_count(), 1);
        let v1 = r.view("a.weight").unwrap();
        let v2 = v1.clone();
        assert_eq!(r.mapping_ref_count(), 3);
        assert_eq!(v2.mapping_ref_count(), 3);
        drop(v2);
        assert_eq!(r.mapping_ref_count(), 2);
        drop(r);
        assert_eq!(v1.mapping_ref_count(), 1);
        assert_eq!(v1.to_f32_vec().unwrap(), vec![1.0, -2.5, 3.25, 0.0, 7.5, 1e-8]);
        assert_eq!(v1.shape(), &[2, 3]);
        assert_eq!(v1.name(), "a.weight");
    }

    #[test]
    fn f32_slice_matches_decoded_values_exactly() {
        let tmp = TempGguf::new(&two_tensor_file(3));
        let r = GgufReader::open(&tmp.0).unwrap();
        let v = r.view("a.weight").unwrap();
        let slice = v.as_f32_slice().expect("mapping is page aligned and data is 32-aligned");
        let copy = v.to_f32_vec().unwrap();
        assert_eq!(slice.len(), 6);
        for (a, b) in slice.iter().zip(&copy) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(r.view("b.bias").unwrap().as_f32_slice().is_none());
        assert!(r.view("b.bias").unwrap().to_f32_vec().is_none());
    }

    #[test]
    fn default_alignment_is_32_when_key_absent() {
        let bytes = build(3, None, 32, &[T { name: "x", shape: vec![1], ty: 24, data: vec![9] }]);
        let tmp = TempGguf::new(&bytes);
        let r = GgufReader::open(&tmp.0).unwrap();
        assert_eq!(r.alignment(), DEFAULT_ALIGNMENT);
        assert_eq!(r.tensor_bytes("x").unwrap(), &[9u8]);
    }

    #[test]
    fn custom_alignment_is_honoured() {
        let bytes = build(
            3,
            Some(64),
            64,
            &[
                T { name: "x", shape: vec![3], ty: 24, data: vec![1, 2, 3] },
                T { name: "y", shape: vec![2], ty: 24, data: vec![8, 9] },
            ],
        );
        let tmp = TempGguf::new(&bytes);
        let r = GgufReader::open(&tmp.0).unwrap();
        assert_eq!(r.alignment(), 64);
        assert_eq!(r.entry("y").unwrap().info.offset, 64);
        assert_eq!(r.tensor_bytes("y").unwrap(), &[8u8, 9]);
    }

    #[test]
    fn zero_and_non_power_of_two_alignment_rejected() {
        for bad in [0u32, 24] {
            let bytes = build(3, Some(bad), 32, &[]);
            let tmp = TempGguf::new(&bytes);
            match GgufReader::open(&tmp.0) {
                Err(ReaderError::BadAlignment(a)) => assert_eq!(a, u64::from(bad)),
                other => panic!("expected BadAlignment for {bad}, got {other:?}"),
            }
        }
    }

    #[test]
    fn unknown_tensor_name_is_an_error_not_a_panic() {
        let tmp = TempGguf::new(&two_tensor_file(3));
        let r = GgufReader::open(&tmp.0).unwrap();
        assert!(matches!(r.tensor_bytes("nope"), Err(ReaderError::TensorNotFound(n)) if n == "nope"));
        assert!(matches!(r.view("nope"), Err(ReaderError::TensorNotFound(_))));
    }

    #[test]
    fn bad_magic_version_and_truncation_are_rejected() {
        let mut bytes = two_tensor_file(3);
        bytes[0] = b'X';
        let tmp = TempGguf::new(&bytes);
        assert!(matches!(GgufReader::open(&tmp.0), Err(ReaderError::BadMagic(m)) if m[0] == b'X'));

        let mut bytes = two_tensor_file(3);
        bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
        let tmp2 = TempGguf::new(&bytes);
        assert!(matches!(GgufReader::open(&tmp2.0), Err(ReaderError::UnsupportedVersion(99))));

        let tmp3 = TempGguf::new(b"GGU");
        assert!(matches!(GgufReader::open(&tmp3.0), Err(ReaderError::Truncated { .. })));

        let tmp4 = TempGguf::new(&[]);
        assert!(matches!(GgufReader::open(&tmp4.0), Err(ReaderError::Truncated { actual: 0, .. })));
    }

    #[test]
    fn data_cut_short_is_out_of_bounds() {
        let full = two_tensor_file(3);
        let tmp = TempGguf::new(&full[..full.len() - 2]);
        match GgufReader::open(&tmp.0) {
            Err(ReaderError::Validation(TensorValidationError::OutOfBounds { tensor, .. })) => assert_eq!(tensor, "b.bias"),
            other => panic!("expected OutOfBounds, got {other:?}"),
        }
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let p = std::env::temp_dir().join("atlas044_definitely_missing.gguf");
        assert!(matches!(GgufReader::open(&p), Err(ReaderError::Io(_))));
    }

    #[test]
    fn duplicate_tensor_names_rejected() {
        let bytes = build(
            3,
            Some(32),
            32,
            &[
                T { name: "dup", shape: vec![1], ty: 24, data: vec![1] },
                T { name: "dup", shape: vec![1], ty: 24, data: vec![2] },
            ],
        );
        let tmp = TempGguf::new(&bytes);
        assert!(matches!(GgufReader::open(&tmp.0), Err(ReaderError::DuplicateTensor(n)) if n == "dup"));
    }

    #[test]
    fn absurd_rank_rejected_before_allocation() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        put_str(&mut bytes, 3, "t");
        bytes.extend_from_slice(&1_000_000u32.to_le_bytes()); // n_dims
        let tmp = TempGguf::new(&bytes);
        assert!(matches!(GgufReader::open(&tmp.0), Err(ReaderError::TensorTable(_))));
    }

    #[test]
    fn tensor_count_above_sanity_limit_rejected() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(MAX_TENSOR_COUNT + 1).to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let tmp = TempGguf::new(&bytes);
        assert!(matches!(GgufReader::open(&tmp.0), Err(ReaderError::CountLimit { field: "tensor_count", .. })));
    }

    #[test]
    fn misaligned_tensor_offset_rejected() {
        let mut bytes = build(3, Some(32), 32, &[T { name: "x", shape: vec![1], ty: 24, data: vec![1] }]);
        // Find the tensor-info row: u64 name length 1, 'x', u32 n_dims, u64 dim, u32 type, u64 offset.
        let name_pos = bytes.windows(9).position(|w| w == [1, 0, 0, 0, 0, 0, 0, 0, b'x']).unwrap();
        let off_pos = name_pos + 9 + 4 + 8 + 4;
        assert_eq!(&bytes[off_pos..off_pos + 8], &0u64.to_le_bytes(), "located the offset field");
        bytes[off_pos..off_pos + 8].copy_from_slice(&5u64.to_le_bytes());
        let tmp = TempGguf::new(&bytes);
        assert!(matches!(
            GgufReader::open(&tmp.0),
            Err(ReaderError::Validation(TensorValidationError::MisalignedOffset { .. }))
        ));
    }

    #[test]
    fn empty_tensor_table_is_valid() {
        let tmp = TempGguf::new(&build(3, None, 32, &[]));
        let r = GgufReader::open(&tmp.0).unwrap();
        assert_eq!(r.tensor_count(), 0);
        assert_eq!(r.tensor_names().count(), 0);
    }

    // ---------------------------------------------------------------- golden fixtures
    fn fixtures() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("fixtures").join("golden_llama_tiny")
    }

    /// Minimal safetensors reader: returns (name -> (start, end)) data offsets and the data base.
    fn safetensors_index(bytes: &[u8]) -> (HashMap<String, (usize, usize)>, usize) {
        let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&bytes[8..8 + hlen]).unwrap();
        let mut out = HashMap::new();
        let mut rest = header;
        while let Some(q) = rest.find("\"data_offsets\"") {
            // The tensor name is the last quoted key before this object's `{`.
            let before = &rest[..q];
            let obj_open = before.rfind('{').unwrap();
            let name_end = before[..obj_open].rfind('"').unwrap();
            let name_start = before[..name_end].rfind('"').unwrap() + 1;
            let name = before[name_start..name_end].to_string();
            let after = &rest[q..];
            let lb = after.find('[').unwrap();
            let rb = after.find(']').unwrap();
            let nums: Vec<usize> = after[lb + 1..rb].split(',').map(|s| s.trim().parse().unwrap()).collect();
            out.insert(name, (nums[0], nums[1]));
            rest = &after[rb..];
        }
        (out, 8 + hlen)
    }

    #[test]
    fn golden_f32_gguf_matches_pytorch_safetensors_with_zero_error() {
        let dir = fixtures();
        let gguf = GgufReader::open(dir.join("model_f32.gguf")).unwrap();
        let st_bytes = std::fs::read(dir.join("single_safetensors").join("model.safetensors")).unwrap();
        let (st_index, st_base) = safetensors_index(&st_bytes);
        assert_eq!(gguf.tensor_count(), 21);
        assert_eq!(st_index.len(), 21, "safetensors reference must hold the same 21 tensors");

        let mut compared = 0usize;
        let mut max_abs_err = 0.0f64;
        for entry in gguf.entries() {
            let name = entry.info.name.as_str();
            let view = gguf.view(name).unwrap();
            assert_eq!(view.ggml_type(), GGML_TYPE_F32, "{name}");
            let (s, e) = st_index[name];
            let reference = &st_bytes[st_base + s..st_base + e];
            assert_eq!(view.bytes().len(), reference.len(), "{name} byte length");
            assert_eq!(view.bytes(), reference, "{name} bytes differ from the PyTorch reference");

            let got = view.as_f32_slice().expect("f32 tensor is 4-aligned in the mapping");
            let want: Vec<f32> = reference.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                max_abs_err = max_abs_err.max((f64::from(*g) - f64::from(*w)).abs());
                assert_eq!(g.to_bits(), w.to_bits(), "{name}");
            }
            compared += got.len();
        }
        assert!(compared > 10_000, "compared only {compared} floats");
        assert_eq!(max_abs_err, 0.0);
    }

    #[test]
    fn golden_f32_views_borrow_straight_from_the_mapping() {
        let gguf = GgufReader::open(fixtures().join("model_f32.gguf")).unwrap();
        let base = gguf.mapping().as_slice().as_ptr() as usize;
        for e in gguf.entries() {
            let p = gguf.tensor_bytes(&e.info.name).unwrap().as_ptr() as usize;
            assert_eq!(p, base + e.range.start as usize);
        }
    }

    #[test]
    fn golden_q8_0_gguf_opens_and_every_range_is_in_bounds() {
        let r = GgufReader::open(fixtures().join("model_q8_0.gguf")).unwrap();
        assert_eq!(r.tensor_count(), 21);
        let len = r.mapping().len() as u64;
        for e in r.entries() {
            assert!(e.range.end <= len && e.range.start >= r.data_start());
            assert_eq!(r.tensor_bytes(&e.info.name).unwrap().len() as u64, e.range.nbytes);
        }
    }

    #[test]
    fn golden_corrupt_files_are_rejected() {
        let c = fixtures().join("corrupt");
        assert!(matches!(GgufReader::open(c.join("bad_magic.gguf")), Err(ReaderError::BadMagic(_))));
        assert!(GgufReader::open(c.join("truncated.gguf")).is_err());
    }

    // ---- ATLAS-045: metadata-only open -----------------------------------

    #[test]
    fn metadata_only_opens_golden_and_header_only_prefix() {
        let path = fixtures().join("model_f32.gguf");
        let full = std::fs::read(&path).unwrap();
        let header = open_metadata_only(&path).unwrap();
        assert_eq!(header.version, 3);
        assert_eq!(header.tensor_count(), 21);
        assert!(header.get("model.embed_tokens.weight").is_some(),
                "names: {:?}", header.tensor_names().collect::<Vec<_>>());
        assert!(header.get("lm_head.weight").is_some());
        assert_eq!(header.metadata.get("general.architecture").and_then(|v| v.as_str()), Some("llama"));
        assert_eq!(header.alignment, 32);
        assert_eq!(header.data_start % header.alignment, 0);
        assert!(header.header_len < full.len(), "header ends before tensor data");

        // A file with ONLY the header bytes (zero tensor data pages) opens:
        let tmp = TempGguf::new(&full[..header.header_len]);
        let header_only = open_metadata_only(&tmp.0).unwrap();
        assert_eq!(header_only.tensor_count(), 21);
        assert_eq!(header_only.header_len, header.header_len);
        assert_eq!(header_only.data_start, header.data_start);
        assert_eq!(header_only.metadata.entries.len(), header.metadata.entries.len());
    }

    #[test]
    fn metadata_only_is_fast_on_golden_fixtures() {
        use std::time::Instant;
        for name in ["model_f32.gguf", "model_q8_0.gguf"] {
            let path = fixtures().join(name);
            // Warm-up (page cache), then median of 31 opens must be < 2 ms.
            open_metadata_only(&path).unwrap();
            let mut times: Vec<std::time::Duration> = Vec::new();
            for _ in 0..31 {
                let t0 = Instant::now();
                let h = open_metadata_only(&path).unwrap();
                assert_eq!(h.tensor_count(), 21);
                times.push(t0.elapsed());
            }
            times.sort();
            let median = times[times.len() / 2];
            assert!(median < std::time::Duration::from_millis(2),
                    "{name}: median metadata-only open {median:?} >= 2ms");
        }
    }

    #[test]
    fn metadata_only_rejects_corrupt_truncated_and_bad_files() {
        let c = fixtures().join("corrupt");
        assert!(matches!(open_metadata_only(c.join("bad_magic.gguf")), Err(ReaderError::BadMagic(_))));
        assert!(open_metadata_only(c.join("truncated.gguf")).is_err());

        let full = std::fs::read(fixtures().join("model_f32.gguf")).unwrap();
        let header = open_metadata_only(fixtures().join("model_f32.gguf")).unwrap();
        // Truncated mid-tensor-table: still an error, never a partial success.
        let tmp = TempGguf::new(&full[..header.header_len - 8]);
        assert!(open_metadata_only(&tmp.0).is_err());
        // Missing file.
        assert!(matches!(open_metadata_only(fixtures().join("nope.gguf")), Err(ReaderError::Io(_))));
    }

    #[test]
    fn metadata_only_parses_synthetic_v2_and_v3_headers() {
        for version in [2u32, 3] {
            let bytes = build(version, Some(32), 32, &[T {
                name: "w",
                shape: vec![4],
                ty: 0,
                data: vec![0u8; 16],
            }]);
            let tmp = TempGguf::new(&bytes);
            let h = open_metadata_only(&tmp.0).unwrap();
            assert_eq!(h.version, version);
            assert_eq!(h.tensor_count(), 1);
            let t = h.get("w").expect("tensor w");
            assert_eq!(t.shape, vec![4]);
            assert_eq!(t.ggml_type, 0);
            assert_eq!(h.alignment, 32);
            // Header-only prefix of the synthetic file also opens.
            let tmp2 = TempGguf::new(&bytes[..h.header_len]);
            assert_eq!(open_metadata_only(&tmp2.0).unwrap().tensor_count(), 1);
        }
    }
}
