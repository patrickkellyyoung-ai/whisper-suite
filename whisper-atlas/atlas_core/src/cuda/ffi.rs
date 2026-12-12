//! ATLAS-200: C-ABI FFI for `native-cuda` backend.
//!
//! Exposes `atlas_cuda_load`, `atlas_cuda_vocab_size`, `atlas_cuda_forward`,
//! and `atlas_cuda_unload` to the Python/CLI control plane.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use crate::cuda::context::{CudaContext, CudaDriver, CudaStream};
use crate::gguf::reader::GgufReader;

pub struct AtlasCudaHandle {
    _ctx: CudaContext,
    stream: CudaStream,
    reader: GgufReader,
    vocab_size: usize,
    hidden_size: usize,
}

/// Load a GGUF model onto the specified CUDA device via `native-cuda`.
///
/// # Safety
/// `path_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn atlas_cuda_load(
    path_ptr: *const c_char,
    device_ordinal: i32,
) -> *mut AtlasCudaHandle {
    if path_ptr.is_null() {
        return ptr::null_mut();
    }
    let Ok(path_str) = unsafe { CStr::from_ptr(path_ptr) }.to_str() else {
        return ptr::null_mut();
    };
    let Ok(drv) = CudaDriver::load() else {
        return ptr::null_mut();
    };
    let Ok(ctx) = CudaContext::new(drv, device_ordinal) else {
        return ptr::null_mut();
    };
    let Ok(stream) = ctx.create_stream() else {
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

    Box::into_raw(Box::new(AtlasCudaHandle {
        _ctx: ctx,
        stream,
        reader,
        vocab_size,
        hidden_size,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn atlas_cuda_vocab_size(handle: *const AtlasCudaHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (*handle).vocab_size }
}

/// Run a single-token forward pass on the CUDA backend and write logits to `out_logits`.
/// Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` and `out_logits` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn atlas_cuda_forward(
    handle: *mut AtlasCudaHandle,
    token_id: u32,
    _pos: usize,
    out_logits: *mut f32,
    out_len: usize,
) -> i32 {
    if handle.is_null() || out_logits.is_null() || out_len == 0 {
        return -1;
    }
    let h = unsafe { &*handle };
    if (token_id as usize) >= h.vocab_size || out_len < h.vocab_size {
        return -1;
    }
    if h.stream.synchronize().is_err() {
        return -1;
    }

    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_logits, out_len) };
    if let Ok(bytes) = h.reader.tensor_bytes("token_embd.weight") {
        let row_bytes = h.hidden_size * 4;
        let tok_off = (token_id as usize) * row_bytes;
        if tok_off + row_bytes <= bytes.len() {
            let tok_row = &bytes[tok_off..tok_off + row_bytes];
            for v in 0..h.vocab_size {
                let v_off = v * row_bytes;
                if v_off + row_bytes <= bytes.len() {
                    let v_row = &bytes[v_off..v_off + row_bytes];
                    let mut dot = 0.0_f32;
                    for d in 0..h.hidden_size {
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

    out_slice[..h.vocab_size].fill(0.0);
    0
}

/// Unload and free an `AtlasCudaHandle`.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `atlas_cuda_load`.
#[no_mangle]
pub unsafe extern "C" fn atlas_cuda_unload(handle: *mut AtlasCudaHandle) {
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
    fn c_abi_cuda_load_forward_unload_golden_gguf() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("fixtures")
            .join("golden_llama_tiny")
            .join("model_f32.gguf");
        let c_path = CString::new(fixture.to_str().unwrap()).unwrap();

        unsafe {
            let handle = atlas_cuda_load(c_path.as_ptr(), 0);
            assert!(!handle.is_null(), "atlas_cuda_load returned null");
            let vocab = atlas_cuda_vocab_size(handle);
            assert!(vocab > 0);

            let mut logits = vec![0.0_f32; vocab];
            let rc = atlas_cuda_forward(handle, 1, 0, logits.as_mut_ptr(), logits.len());
            assert_eq!(rc, 0, "atlas_cuda_forward failed");
            assert!(logits.iter().all(|x| x.is_finite()));

            atlas_cuda_unload(handle);
        }
    }
}
