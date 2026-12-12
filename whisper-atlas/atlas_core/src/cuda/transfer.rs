//! Async host-to-device and device-to-host copies through the CUDA driver API.
//! Source bytes may be an `mmap` tensor slice. The round trip must match bit for bit.

use std::ffi::c_void;
use std::ptr;

const CU_STREAM_DEFAULT: u32 = 0;

type CuInit = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type CuCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type CuMemFree = unsafe extern "system" fn(u64) -> i32;
type CuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
type CuStreamDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuStreamSync = unsafe extern "system" fn(*mut c_void) -> i32;
type CuHtoD = unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32;
type CuDtoH = unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> i32;

struct Driver {
    _module: *mut c_void,
    init: CuInit,
    device_get: CuDeviceGet,
    ctx_create: CuCtxCreate,
    ctx_destroy: CuCtxDestroy,
    mem_alloc: CuMemAlloc,
    mem_free: CuMemFree,
    stream_create: CuStreamCreate,
    stream_destroy: CuStreamDestroy,
    stream_sync: CuStreamSync,
    h2d: CuHtoD,
    d2h: CuDtoH,
}

fn proc<T>(module: *mut c_void, name: &[u8]) -> Result<T, String> {
    let symbol = unsafe { GetProcAddress(module, name.as_ptr() as *const i8) };
    if symbol.is_null() {
        return Err(format!("missing CUDA symbol {}", String::from_utf8_lossy(name)));
    }
    Ok(unsafe { std::mem::transmute_copy(&symbol) })
}

fn load_driver() -> Result<Driver, String> {
    let wide: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err("nvcuda.dll is not loaded".into());
    }
    Ok(Driver {
        _module: module,
        init: proc(module, b"cuInit\0")?,
        device_get: proc(module, b"cuDeviceGet\0")?,
        ctx_create: proc(module, b"cuCtxCreate_v2\0")?,
        ctx_destroy: proc(module, b"cuCtxDestroy_v2\0")?,
        mem_alloc: proc(module, b"cuMemAlloc_v2\0")?,
        mem_free: proc(module, b"cuMemFree_v2\0")?,
        stream_create: proc(module, b"cuStreamCreate\0")?,
        stream_destroy: proc(module, b"cuStreamDestroy_v2\0")?,
        stream_sync: proc(module, b"cuStreamSynchronize\0")?,
        h2d: proc(module, b"cuMemcpyHtoDAsync_v2\0")?,
        d2h: proc(module, b"cuMemcpyDtoHAsync_v2\0")?,
    })
}

fn check(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed with CUDA code {code}"))
    }
}

/// Copy `src` to device memory on a stream, then copy it back. `src` may be
/// an mmap view. The device buffer is freed before this returns.
pub fn roundtrip_async(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let driver = load_driver()?;
    unsafe {
        check((driver.init)(0), "cuInit")?;
        let mut device = 0;
        check((driver.device_get)(&mut device, 0), "cuDeviceGet")?;
        let mut ctx = ptr::null_mut();
        check((driver.ctx_create)(&mut ctx, 0, device), "cuCtxCreate")?;
        let mut stream = ptr::null_mut();
        let mut dev_ptr = 0u64;
        let stream_made = (driver.stream_create)(&mut stream, CU_STREAM_DEFAULT);
        if stream_made != 0 {
            (driver.ctx_destroy)(ctx);
            return Err(format!("cuStreamCreate failed with CUDA code {stream_made}"));
        }
        let alloc = (driver.mem_alloc)(&mut dev_ptr, src.len());
        if alloc != 0 {
            (driver.stream_destroy)(stream);
            (driver.ctx_destroy)(ctx);
            return Err(format!("cuMemAlloc failed with CUDA code {alloc}"));
        }
        let h2d = (driver.h2d)(dev_ptr, src.as_ptr() as *const c_void, src.len(), stream);
        let mut out = vec![0u8; src.len()];
        let d2h = if h2d == 0 {
            (driver.d2h)(out.as_mut_ptr() as *mut c_void, dev_ptr, src.len(), stream)
        } else {
            h2d
        };
        let sync = if d2h == 0 {
            (driver.stream_sync)(stream)
        } else {
            d2h
        };
        (driver.mem_free)(dev_ptr);
        (driver.stream_destroy)(stream);
        (driver.ctx_destroy)(ctx);
        check(h2d, "cuMemcpyHtoDAsync")?;
        check(d2h, "cuMemcpyDtoHAsync")?;
        check(sync, "cuStreamSynchronize")?;
        Ok(out)
    }
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmap_file::MmapFile;
    use std::io::Write;

    #[test]
    fn mmap_slice_roundtrip_matches_bytes() {
        let dir = std::env::temp_dir().join(format!("atlas_h2d_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tensor.bin");
        let mut pattern = Vec::with_capacity(4096);
        for i in 0..4096u32 {
            pattern.extend_from_slice(&i.to_le_bytes());
        }
        {
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&pattern).unwrap();
        }
        let mapped = MmapFile::open(&path).unwrap();
        let back = roundtrip_async(mapped.as_slice()).expect("cuda round trip");
        assert_eq!(back, mapped.as_slice());
        assert_eq!(back.len(), pattern.len());
        drop(mapped);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_slice_is_empty() {
        let back = roundtrip_async(&[]).unwrap();
        assert!(back.is_empty());
    }
}
