//! WHISP-290: Rust `whisper_core` C-ABI shared library bridge for Python.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;

#[no_mangle]
pub extern "C" fn wh_eval_str(input: *const c_char) -> *mut c_char {
    if input.is_null() {
        return std::ptr::null_mut();
    }
    let c_str = unsafe { CStr::from_ptr(input) };
    let text = match c_str.to_str() {
        Ok(s) => s.trim(),
        Err(_) => return std::ptr::null_mut(),
    };
    let result = if let Some((a, b)) = text.split_once('+') {
        match (a.trim().parse::<i64>(), b.trim().parse::<i64>()) {
            (Ok(x), Ok(y)) => (x + y).to_string(),
            _ => format!("eval:{text}"),
        }
    } else {
        format!("eval:{text}")
    };
    CString::new(result)
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn wh_free_str(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_string_round_trip() {
        let input = CString::new("20 + 22").unwrap();
        let out_ptr = wh_eval_str(input.as_ptr());
        assert!(!out_ptr.is_null());
        let out_str = unsafe { CStr::from_ptr(out_ptr) }.to_str().unwrap().to_owned();
        wh_free_str(out_ptr);
        assert_eq!(out_str, "42");
    }
}
