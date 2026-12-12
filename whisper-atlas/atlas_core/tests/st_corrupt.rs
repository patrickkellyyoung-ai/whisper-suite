//! ATLAS-072: corrupt-safetensors robustness. Every malformed input must come
//! back as a structured `ReaderError` - never a panic, never silent success.

use atlas_core::safetensors::reader::{ReaderError, SafetensorsReader};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to a unique scratch file, run `open`, delete the file.
fn open_bytes(bytes: &[u8]) -> Result<SafetensorsReader, ReaderError> {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let mut p: PathBuf = std::env::temp_dir();
    p.push(format!("atlas072_{}_{}.safetensors", std::process::id(), n));
    std::fs::write(&p, bytes).unwrap();
    let r = SafetensorsReader::open(&p);
    // The mapping may hold the file on Windows; drop result handling below.
    let out = r;
    let _ = std::fs::remove_file(&p);
    out
}

fn file(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut v = (header.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(header);
    v.extend_from_slice(data);
    v
}

fn valid() -> Vec<u8> {
    file(
        br#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"I32","shape":[1],"data_offsets":[4,8]}}"#,
        &[1, 2, 3, 4, 9, 0, 0, 0],
    )
}

#[test]
fn baseline_valid_file_opens() {
    let r = open_bytes(&valid()).expect("valid file must open");
    assert_eq!(r.tensor_count(), 2);
    assert_eq!(r.tensor_bytes("a").unwrap(), &[1, 2, 3, 4]);
}

#[test]
fn huge_header_len_is_rejected() {
    let mut v = u64::MAX.to_le_bytes().to_vec();
    v.extend_from_slice(b"{}");
    assert!(matches!(open_bytes(&v), Err(ReaderError::HeaderTooLarge { .. })));
    // Just over the cap.
    let mut v = 100_000_001u64.to_le_bytes().to_vec();
    v.extend_from_slice(b"{}");
    assert!(matches!(open_bytes(&v), Err(ReaderError::HeaderTooLarge { .. })));
}

#[test]
fn header_len_past_end_of_file_is_rejected() {
    // Under the cap but larger than the file.
    let mut v = 1000u64.to_le_bytes().to_vec();
    v.extend_from_slice(b"{}");
    assert!(matches!(open_bytes(&v), Err(ReaderError::HeaderOutOfBounds { .. })));
    // Exactly one byte too long.
    let mut v = 3u64.to_le_bytes().to_vec();
    v.extend_from_slice(b"{}");
    assert!(matches!(open_bytes(&v), Err(ReaderError::HeaderOutOfBounds { .. })));
}

#[test]
fn truncated_prefix_is_rejected() {
    for n in 0..8 {
        let v = vec![0u8; n];
        match open_bytes(&v) {
            Err(ReaderError::TooShort { actual }) => assert_eq!(actual, n),
            Err(ReaderError::Io(_)) => {} // some mappers refuse empty files; still structured
            other => panic!("len {n}: unexpected {other:?}"),
        }
    }
}

#[test]
fn invalid_utf8_header_is_rejected() {
    let cases: [&[u8]; 4] = [
        b"{\"\xFF\xFE\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        b"{\"a\":{\"dtype\":\"U\xC3\x28\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        b"\xFF\xFF\xFF\xFF",
        b"{\"a\":\"\xED\xA0\x80\"}", // lone surrogate encoded in UTF-8 is invalid
    ];
    for h in cases {
        match open_bytes(&file(h, &[0])) {
            Err(ReaderError::InvalidJson(_))
            | Err(ReaderError::InvalidHeader(_))
            | Err(ReaderError::UnknownDtype { .. }) => {}
            other => panic!("header {h:?}: unexpected {other:?}"),
        }
    }
}

#[test]
fn negative_offsets_are_rejected() {
    for h in [
        &br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[-1,1]}}"#[..],
        &br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,-2]}}"#[..],
        &br#"{"a":{"dtype":"U8","shape":[-2],"data_offsets":[0,2]}}"#[..],
        &br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0.5,2]}}"#[..],
    ] {
        match open_bytes(&file(h, &[0, 0])) {
            Err(ReaderError::InvalidJson(_)) | Err(ReaderError::InvalidHeader(_)) => {}
            other => panic!("header {:?}: unexpected {other:?}", String::from_utf8_lossy(h)),
        }
    }
}

#[test]
fn reversed_offsets_are_rejected() {
    let h = br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[2,0]}}"#;
    assert!(matches!(open_bytes(&file(h, &[0, 0])), Err(ReaderError::InvalidHeader(_))));
}

#[test]
fn out_of_bounds_offsets_are_rejected() {
    // Declares 8 bytes, only 4 present.
    let h = br#"{"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}"#;
    assert!(matches!(open_bytes(&file(h, &[0; 4])), Err(ReaderError::HeaderOutOfBounds { .. })));
    // Starts far beyond the file.
    let h = br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[1000,1002]}}"#;
    assert!(open_bytes(&file(h, &[0; 2])).is_err());
    // u64::MAX-scale offsets must not overflow-panic.
    let h = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[18446744073709551614,18446744073709551615]}}"#;
    assert!(open_bytes(&file(h, &[0])).is_err());
    let h = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[18446744073709551615,18446744073709551616]}}"#;
    assert!(open_bytes(&file(h, &[0])).is_err());
}

#[test]
fn size_mismatch_overflow_gap_overlap_trailing() {
    let h = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
    assert!(matches!(open_bytes(&file(h, &[0; 4])), Err(ReaderError::SizeMismatch { .. })));

    let h = br#"{"a":{"dtype":"F32","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,0]}}"#;
    assert!(matches!(open_bytes(&file(h, &[])), Err(ReaderError::Overflow { .. })));

    let h = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}}"#;
    assert!(matches!(open_bytes(&file(h, &[0; 3])), Err(ReaderError::Gap { .. })));

    let h = br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#;
    assert!(matches!(open_bytes(&file(h, &[0; 3])), Err(ReaderError::Overlap { .. })));

    let h = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    assert!(matches!(open_bytes(&file(h, &[0; 5])), Err(ReaderError::TrailingBytes { .. })));
}

#[test]
fn unknown_dtype_and_malformed_json_shapes() {
    for dt in ["F128", "f32", "FLOAT", "", "I4"] {
        let h = format!(r#"{{"a":{{"dtype":"{dt}","shape":[1],"data_offsets":[0,8]}}}}"#);
        assert!(
            matches!(open_bytes(&file(h.as_bytes(), &[0; 8])), Err(ReaderError::UnknownDtype { .. })),
            "dtype {dt:?}"
        );
    }
    for h in [
        &b"[]"[..],
        &b"null"[..],
        &b"{"[..],
        &b""[..],
        &br#"{"a":1}"#[..],
        &br#"{"a":{"dtype":5,"shape":[1],"data_offsets":[0,1]}}"#[..],
        &br#"{"a":{"dtype":"U8","shape":"x","data_offsets":[0,1]}}"#[..],
        &br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#[..],
        &br#"{"__metadata__":{"k":1}}"#[..],
        &br#"{"__metadata__":[]}"#[..],
    ] {
        assert!(open_bytes(&file(h, &[0])).is_err(), "should reject {:?}", String::from_utf8_lossy(h));
    }
}

#[test]
fn deeply_nested_json_does_not_overflow_the_stack() {
    let mut h = Vec::new();
    h.extend(std::iter::repeat(b'[').take(100_000));
    h.extend(std::iter::repeat(b']').take(100_000));
    assert!(open_bytes(&file(&h, &[])).is_err());
    let mut h = br#"{"a":"#.to_vec();
    h.extend(std::iter::repeat(b'{').take(50_000));
    assert!(open_bytes(&file(&h, &[])).is_err());
}

#[test]
fn every_single_byte_mutation_never_panics() {
    let base = valid();
    let mut errs = 0usize;
    let mut oks = 0usize;
    for i in 0..base.len() {
        for val in [0x00u8, 0xFF, 0x7F, 0x22, 0x2D] {
            let mut m = base.clone();
            m[i] = val;
            match open_bytes(&m) {
                Ok(_) => oks += 1,
                Err(_) => errs += 1,
            }
        }
    }
    assert!(errs > 0, "mutations must trigger structured errors");
    assert!(oks + errs == base.len() * 5);
}

#[test]
fn every_truncation_never_panics_and_only_full_file_opens() {
    let base = valid();
    for n in 0..base.len() {
        assert!(
            open_bytes(&base[..n]).is_err(),
            "truncation to {n} bytes must be rejected"
        );
    }
    assert!(open_bytes(&base).is_ok());
}
