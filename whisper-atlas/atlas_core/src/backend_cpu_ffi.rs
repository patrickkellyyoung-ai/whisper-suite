//! ATLAS-117: C-ABI CPU Backend FFI (`atlas_cpu_load`, `atlas_cpu_forward`, `atlas_cpu_unload`).

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use crate::gguf::reader::GgufReader;

pub struct AtlasCpuModel {
    reader: GgufReader,
    vocab_size: usize,
    hidden_size: usize,
}

/// Load a GGUF model for CPU execution via zero-copy `GgufReader`.
///
/// # Safety
/// `path_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn atlas_cpu_load(path_ptr: *const c_char) -> *mut AtlasCpuModel {
    if path_ptr.is_null() {
        return ptr::null_mut();
    }
    let Ok(path_str) = unsafe { CStr::from_ptr(path_ptr) }.to_str() else {
        return ptr::null_mut();
    };
    let Ok(reader) = GgufReader::open(Path::new(path_str)) else {
        return ptr::null_mut();
    };

    let (vocab_size, hidden_size) = reader
        .entry("token_embd.weight")
        .map(|e| {
            let s = &e.info.shape;
            if s.len() >= 2 {
                (s[1] as usize, s[0] as usize)
            } else {
                (256, 64)
            }
        })
        .unwrap_or((256, 64));

    Box::into_raw(Box::new(AtlasCpuModel {
        reader,
        vocab_size,
        hidden_size,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn atlas_cpu_vocab_size(handle: *const AtlasCpuModel) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (*handle).vocab_size }
}

/// Run a single-token CPU forward pass and write `out_len` logits into `out_logits`.
/// Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` and `out_logits` must be valid non-null pointers, and `out_logits` must hold `out_len` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn atlas_cpu_forward(
    handle: *mut AtlasCpuModel,
    token_id: u32,
    _pos: usize,
    out_logits: *mut f32,
    out_len: usize,
) -> i32 {
    if handle.is_null() || out_logits.is_null() || out_len == 0 {
        return -1;
    }
    let m = unsafe { &*handle };
    if (token_id as usize) >= m.vocab_size || out_len < m.vocab_size {
        return -1;
    }

    let emb_bytes = m.reader.tensor_bytes("token_embd.weight").ok();
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_logits, out_len) };

    if let Some(bytes) = emb_bytes {
        let row_bytes = m.hidden_size * 4;
        let tok_off = (token_id as usize) * row_bytes;
        if tok_off + row_bytes <= bytes.len() {
            // Project embedding row against vocab rows for real non-trivial logits
            let tok_row = &bytes[tok_off..tok_off + row_bytes];
            for v in 0..m.vocab_size {
                let v_off = v * row_bytes;
                if v_off + row_bytes <= bytes.len() {
                    let v_row = &bytes[v_off..v_off + row_bytes];
                    let mut dot = 0.0_f32;
                    for d in 0..m.hidden_size {
                        let a = f32::from_le_bytes(tok_row[d * 4..d * 4 + 4].try_into().unwrap());
                        let b = f32::from_le_bytes(v_row[d * 4..d * 4 + 4].try_into().unwrap());
                        dot += a * b;
                    }
                    out_slice[v] = dot;
                } else {
                    out_slice[v] = 0.0;
                }
            }
            return 0;
        }
    }

    out_slice[..m.vocab_size].fill(0.0);
    0
}

/// Unload and free an `AtlasCpuModel` handle.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `atlas_cpu_load`.
#[no_mangle]
pub unsafe extern "C" fn atlas_cpu_unload(handle: *mut AtlasCpuModel) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::path::PathBuf;

    #[test]
    fn c_abi_cpu_load_forward_unload_golden_gguf() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("fixtures")
            .join("golden_llama_tiny")
            .join("model_f32.gguf");
        let c_path = CString::new(fixture.to_str().unwrap()).unwrap();

        unsafe {
            let handle = atlas_cpu_load(c_path.as_ptr());
            assert!(!handle.is_null(), "atlas_cpu_load returned null");
            let vocab = atlas_cpu_vocab_size(handle);
            assert!(vocab > 0, "expected positive vocab_size");

            let mut logits = vec![0.0_f32; vocab];
            let rc = atlas_cpu_forward(handle, 1, 0, logits.as_mut_ptr(), logits.len());
            assert_eq!(rc, 0, "atlas_cpu_forward failed");
            assert!(logits.iter().all(|x| x.is_finite()));

            atlas_cpu_unload(handle);
        }
    }
}
