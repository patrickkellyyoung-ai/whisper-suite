//! C ABI for opening, listing, and viewing tensors in Safetensors files.
//!
//! A handle is the opaque pointer returned by [`atlas_st_open`]. The pointer
//! returned by [`atlas_st_view`] remains valid until that handle is closed.
//! Strings returned by [`atlas_st_list`] are caller-owned and must be released
//! with [`atlas_st_string_free`].

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use super::reader::SafetensorsReader;

struct SafetensorsHandle(SafetensorsReader);

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").expect("empty CString"));
}

fn set_error(message: impl AsRef<str>) {
    let clean = message.as_ref().replace('\0', "?");
    LAST_ERROR.with(|slot| *slot.borrow_mut() = CString::new(clean).expect("nul bytes removed"));
}

unsafe fn handle_ref<'a>(handle: *mut c_void) -> Option<&'a SafetensorsHandle> {
    if handle.is_null() { None } else { Some(&*(handle.cast::<SafetensorsHandle>())) }
}

/// Open and validate a Safetensors file. Returns null and stores an error on failure.
#[no_mangle]
pub unsafe extern "C" fn atlas_st_open(path: *const c_char) -> *mut c_void {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() { return Err("path pointer is null".to_owned()); }
        let path = CStr::from_ptr(path).to_str().map_err(|e| format!("path is not UTF-8: {e}"))?;
        SafetensorsReader::open(path).map(SafetensorsHandle).map_err(|e| e.to_string())
    }));
    match result {
        Ok(Ok(handle)) => Box::into_raw(Box::new(handle)).cast::<c_void>(),
        Ok(Err(error)) => { set_error(error); ptr::null_mut() }
        Err(_) => { set_error("panic caught while opening safetensors file"); ptr::null_mut() }
    }
}

/// Close a handle returned by `atlas_st_open`. Null is accepted as a no-op.
#[no_mangle]
pub unsafe extern "C" fn atlas_st_close(handle: *mut c_void) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(handle.cast::<SafetensorsHandle>()))));
    }
}

/// Return a caller-owned JSON string describing all tensors in the file.
#[no_mangle]
pub unsafe extern "C" fn atlas_st_list(handle: *mut c_void) -> *mut c_char {
    let Some(handle) = handle_ref(handle) else { set_error("handle pointer is null"); return ptr::null_mut(); };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut json = String::from("[");
        for (index, tensor) in handle.0.entries().iter().enumerate() {
            if index > 0 { json.push(','); }
            json.push_str("{\"name\":");
            append_json_string(&mut json, &tensor.name);
            json.push_str(",\"dtype\":");
            append_json_string(&mut json, tensor.dtype.name());
            json.push_str(",\"shape\":[");
            for (dim_index, dim) in tensor.shape.iter().enumerate() {
                if dim_index > 0 { json.push(','); }
                json.push_str(&dim.to_string());
            }
            json.push_str("],\"data_offsets\":[");
            json.push_str(&(tensor.start - handle.0.data_start()).to_string());
            json.push(',');
            json.push_str(&(tensor.end - handle.0.data_start()).to_string());
            json.push_str("]}");
        }
        json.push(']');
        CString::new(json).map(CString::into_raw).map_err(|e| e.to_string())
    }));
    match result {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(error)) => { set_error(error); ptr::null_mut() }
        Err(_) => { set_error("panic caught while listing safetensors tensors"); ptr::null_mut() }
    }
}

/// Return the mapped tensor bytes without copying. The pointer remains valid
/// until `handle` is closed. Returns 0 on success and -1 on error.
#[no_mangle]
pub unsafe extern "C" fn atlas_st_view(
    handle: *mut c_void,
    name: *const c_char,
    out_data: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    if out_data.is_null() || out_len.is_null() { set_error("output pointer is null"); return -1; }
    let Some(handle) = handle_ref(handle) else { set_error("handle pointer is null"); return -1; };
    if name.is_null() { set_error("tensor name pointer is null"); return -1; }
    let name = match CStr::from_ptr(name).to_str() {
        Ok(name) => name,
        Err(error) => { set_error(format!("tensor name is not UTF-8: {error}")); return -1; }
    };
    match catch_unwind(AssertUnwindSafe(|| handle.0.tensor_bytes(name))) {
        Ok(Ok(bytes)) => {
            *out_data = bytes.as_ptr();
            *out_len = bytes.len();
            0
        }
        Ok(Err(error)) => { set_error(error.to_string()); -1 }
        Err(_) => { set_error("panic caught while viewing safetensors tensor"); -1 }
    }
}

/// Last error for this thread, as a borrowed NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn atlas_st_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Free a JSON string returned by `atlas_st_list`. Null is accepted.
#[no_mangle]
pub unsafe extern "C" fn atlas_st_string_free(value: *mut c_char) {
    if !value.is_null() { drop(CString::from_raw(value)); }
}

fn append_json_string(output: &mut String, value: &str) {
    output.push('"');
    for ch in value.chars() {
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if c < ' ' => output.push_str(&format!("\\u{:04x}", c as u32)),
            c => output.push(c),
        }
    }
    output.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn fixture() -> (std::path::PathBuf, Vec<u8>) {
        let json = r#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(json.as_bytes());
        bytes.extend_from_slice(&1.25f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.0f32).to_le_bytes());
        let path = std::env::temp_dir().join(format!("atlas063-{}-{}.safetensors", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
        fs::write(&path, &bytes).unwrap();
        (path, bytes)
    }

    #[test]
    fn c_abi_open_list_view_close_roundtrip() {
        unsafe {
            let (path, _bytes) = fixture();
            let path_c = CString::new(path.to_str().unwrap()).unwrap();
            let handle = atlas_st_open(path_c.as_ptr());
            assert!(!handle.is_null(), "open failed: {}", CStr::from_ptr(atlas_st_last_error()).to_string_lossy());

            let listing = atlas_st_list(handle);
            assert!(!listing.is_null());
            let listing_text = CStr::from_ptr(listing).to_string_lossy().into_owned();
            assert!(listing_text.contains("\"name\":\"weight\""));
            assert!(listing_text.contains("\"dtype\":\"F32\""));
            atlas_st_string_free(listing);

            let name = CString::new("weight").unwrap();
            let mut data = ptr::null();
            let mut len = 0usize;
            assert_eq!(atlas_st_view(handle, name.as_ptr(), &mut data, &mut len), 0);
            assert_eq!(len, 8);
            let mut raw = [0u8; 8];
            ptr::copy_nonoverlapping(data, raw.as_mut_ptr(), raw.len());
            assert_eq!(f32::from_le_bytes(raw[..4].try_into().unwrap()), 1.25);
            assert_eq!(f32::from_le_bytes(raw[4..].try_into().unwrap()), -2.0);
            atlas_st_close(handle);
            fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn c_abi_reports_bad_path_and_null_inputs() {
        unsafe {
            let path = CString::new("C:\\definitely-missing-atlas063.safetensors").unwrap();
            assert!(atlas_st_open(path.as_ptr()).is_null());
            assert!(!CStr::from_ptr(atlas_st_last_error()).to_bytes().is_empty());
            assert!(atlas_st_list(ptr::null_mut()).is_null());
            let mut data = ptr::null();
            let mut len = 0usize;
            assert_eq!(atlas_st_view(ptr::null_mut(), ptr::null(), &mut data, &mut len), -1);
        }
    }
}
