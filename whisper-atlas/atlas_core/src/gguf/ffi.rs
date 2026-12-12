//! ATLAS-046: C-ABI bindings for zero-copy GGUF reader.
//!
//! Exports `atlas_gguf_open`, `atlas_gguf_close`, `atlas_gguf_info`,
//! `atlas_gguf_view`, and `atlas_gguf_free_str` using an opaque handle.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use super::reader::GgufReader;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasTensorView {
    pub ptr: *const u8,
    pub len: usize,
    pub dtype: u32,
}

pub struct AtlasGgufHandle {
    reader: GgufReader,
    info_json: String,
    first_tensor: Option<String>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Open a GGUF file read-only via memory mapping and parse header/metadata/tensor table.
///
/// # Safety
/// `path_ptr` must be a valid, non-null, NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn atlas_gguf_open(path_ptr: *const c_char) -> *mut AtlasGgufHandle {
    if path_ptr.is_null() {
        return ptr::null_mut();
    }
    let c_str = unsafe { CStr::from_ptr(path_ptr) };
    let Ok(path_str) = c_str.to_str() else {
        return ptr::null_mut();
    };
    let Ok(reader) = GgufReader::open(Path::new(path_str)) else {
        return ptr::null_mut();
    };

    let infos = reader.entries();
    let first_tensor = infos.first().map(|t| t.info.name.clone());
    let mut tensor_json_items = Vec::with_capacity(infos.len());
    for t in infos {
        tensor_json_items.push(format!(
            "{{\"name\":{},\"offset\":{},\"nbytes\":{},\"dtype\":{}}}",
            json_escape(&t.info.name),
            t.range.start,
            t.range.nbytes,
            t.info.ggml_type
        ));
    }

    let info_json = format!(
        "{{\"version\":{},\"tensor_count\":{},\"kv_count\":{},\"tensors\":[{}]}}",
        reader.version(),
        infos.len(),
        reader.metadata().entries.len(),
        tensor_json_items.join(",")
    );

    Box::into_raw(Box::new(AtlasGgufHandle {
        reader,
        info_json,
        first_tensor,
    }))
}

/// Close and free an `AtlasGgufHandle` previously returned by `atlas_gguf_open`.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `atlas_gguf_open` that has not yet been closed.
#[no_mangle]
pub unsafe extern "C" fn atlas_gguf_close(handle: *mut AtlasGgufHandle) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Return a newly allocated C string containing JSON metadata & tensor list.
/// Caller must free the returned string with `atlas_gguf_free_str`.
///
/// # Safety
/// `handle` must be a valid pointer returned by `atlas_gguf_open`.
#[no_mangle]
pub unsafe extern "C" fn atlas_gguf_info(handle: *const AtlasGgufHandle) -> *mut c_char {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let h = unsafe { &*handle };
    match CString::new(h.info_json.as_str()) {
        Ok(cs) => cs.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Free a C string returned by `atlas_gguf_info`.
///
/// # Safety
/// `s` must be null or a pointer returned by `atlas_gguf_info`.
#[no_mangle]
pub unsafe extern "C" fn atlas_gguf_free_str(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// Populate `out_view` with a zero-copy pointer and byte length for tensor `name_ptr`.
/// Returns 0 on success, -1 on error or if not found.
///
/// # Safety
/// `handle`, `name_ptr`, and `out_view` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn atlas_gguf_view(
    handle: *const AtlasGgufHandle,
    name_ptr: *const c_char,
    out_view: *mut AtlasTensorView,
) -> i32 {
    if handle.is_null() || name_ptr.is_null() || out_view.is_null() {
        return -1;
    }
    let h = unsafe { &*handle };
    let Ok(name) = unsafe { CStr::from_ptr(name_ptr) }.to_str() else {
        return -1;
    };
    let Ok(bytes) = h.reader.tensor_bytes(name) else {
        return -1;
    };
    let dtype = h
        .reader
        .entry(name)
        .map(|t| t.info.ggml_type)
        .unwrap_or(0);
    unsafe {
        *out_view = AtlasTensorView {
            ptr: bytes.as_ptr(),
            len: bytes.len(),
            dtype,
        };
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn c_abi_roundtrip_golden_gguf() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("fixtures")
            .join("golden_llama_tiny")
            .join("model_f32.gguf");
        let c_path = CString::new(fixture.to_str().unwrap()).unwrap();

        unsafe {
            let handle = atlas_gguf_open(c_path.as_ptr());
            assert!(!handle.is_null(), "atlas_gguf_open returned null");

            let info_ptr = atlas_gguf_info(handle);
            assert!(!info_ptr.is_null(), "atlas_gguf_info returned null");
            let info_str = CStr::from_ptr(info_ptr).to_str().unwrap();
            assert!(info_str.contains("\"tensor_count\":21"), "unexpected info: {info_str}");
            atlas_gguf_free_str(info_ptr);

            let first_name = {
                let h = &*handle;
                CString::new(h.first_tensor.as_deref().unwrap()).unwrap()
            };
            let mut view = AtlasTensorView {
                ptr: ptr::null(),
                len: 0,
                dtype: 0,
            };
            let rc = atlas_gguf_view(handle, first_name.as_ptr(), &mut view);
            assert_eq!(rc, 0, "atlas_gguf_view failed");
            assert!(!view.ptr.is_null());
            assert!(view.len > 0);

            atlas_gguf_close(handle);
        }
    }
}
