//! Adversarial GGUF fixtures: malformed input must return typed errors, never panic.

use atlas_core::gguf::header::{parse_gguf_header, GgufHeaderError, MAX_KV_COUNT};
use atlas_core::gguf::metadata::{parse_gguf_metadata, GgufMetadataError};
use atlas_core::gguf::reader::{GgufReader, ReaderError};
use atlas_core::gguf::tensors::TensorValidationError;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

fn temp_fixture(bytes: &[u8]) -> PathBuf {
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "atlas052-{}-{id}.gguf",
        std::process::id()
    ));
    fs::write(&path, bytes).expect("write temporary GGUF fixture");
    path
}

fn with_reader_error(bytes: &[u8]) -> ReaderError {
    let path = temp_fixture(bytes);
    let result = GgufReader::open(&path).expect_err("corrupt fixture should be rejected");
    fs::remove_file(path).expect("remove temporary GGUF fixture");
    result
}

fn prefix(tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&tensor_count.to_le_bytes());
    bytes.extend_from_slice(&kv_count.to_le_bytes());
    bytes
}

fn tensor(name: &str, dimension: u64, dtype: u32, offset: u64, bytes: &mut Vec<u8>) {
    bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&dimension.to_le_bytes());
    bytes.extend_from_slice(&dtype.to_le_bytes());
    bytes.extend_from_slice(&offset.to_le_bytes());
}

#[test]
fn bad_magic_and_excessive_kv_count_return_header_errors() {
    let mut bad_magic = prefix(0, 0);
    bad_magic[..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        with_reader_error(&bad_magic),
        ReaderError::BadMagic(_)
    ));

    let too_many = prefix(0, MAX_KV_COUNT + 1);
    assert!(matches!(
        with_reader_error(&too_many),
        ReaderError::CountLimit { field: "kv_count", .. }
    ));
    assert!(matches!(
        parse_gguf_header(&too_many),
        Err(GgufHeaderError::SanityLimitExceeded { field: "kv_count", .. })
    ));
}

#[test]
fn truncated_metadata_key_returns_structured_error() {
    let mut bytes = prefix(0, 1);
    bytes.extend_from_slice(&12u64.to_le_bytes()); // v3 key length, body deliberately absent
    bytes.extend_from_slice(b"short");
    assert!(matches!(
        with_reader_error(&bytes),
        ReaderError::Metadata(GgufMetadataError::LengthOverflow { what: "string", .. })
    ));
    assert!(matches!(
        parse_gguf_metadata(&bytes),
        Err(GgufMetadataError::LengthOverflow { what: "string", .. })
    ));
}

#[test]
fn overlapping_and_out_of_bounds_tensor_ranges_are_rejected() {
    let mut overlap = prefix(2, 0);
    tensor("left", 1, 0, 0, &mut overlap);
    tensor("right", 1, 0, 0, &mut overlap);
    overlap.extend_from_slice(&[0; 40]); // pad through aligned data start and both ranges
    let overlap_error = with_reader_error(&overlap);
    assert!(matches!(
        overlap_error,
        ReaderError::Validation(TensorValidationError::Overlapping { .. })
    ), "expected overlapping range error, got {overlap_error:?}");

    let mut oob = prefix(1, 0);
    tensor("past_eof", 1, 0, 32, &mut oob);
    oob.extend_from_slice(&[0; 4]); // aligned data start exists, requested offset does not
    assert!(matches!(
        with_reader_error(&oob),
        ReaderError::Validation(TensorValidationError::OutOfBounds { .. })
    ));
}

#[test]
fn truncated_and_mutated_prefixes_never_unwind() {
    let valid_prefix = prefix(0, 0);
    for end in 0..valid_prefix.len() {
        let candidate = &valid_prefix[..end];
        let caught = std::panic::catch_unwind(|| {
            let header = parse_gguf_header(candidate);
            let metadata = parse_gguf_metadata(candidate);
            (header, metadata)
        });
        assert!(caught.is_ok(), "parser panicked on {end}-byte prefix");
        let (header, metadata) = caught.unwrap();
        assert!(header.is_err());
        assert!(metadata.is_err());
    }

    // Deterministic pseudo-random short inputs exercise field boundaries and
    // count/length decoders without relying on nondeterministic fuzz seeds.
    let mut state = 0xA71A_052u32;
    for len in 0..96usize {
        let mut candidate = vec![0u8; len];
        for byte in &mut candidate {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *byte = state as u8;
        }
        let caught = std::panic::catch_unwind(|| {
            let _ = parse_gguf_header(&candidate);
            let _ = parse_gguf_metadata(&candidate);
        });
        assert!(caught.is_ok(), "parser panicked on deterministic input of {len} bytes");
    }
    println!("ATLAS-052 CORRUPT INPUTS PASS");
}
