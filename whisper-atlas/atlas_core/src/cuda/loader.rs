//! Dynamic loader for `nvcuda.dll` and `cublas64_12.dll` without compile-time nvcc.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::ptr;

type HModule = *mut c_void;
type FarProc = *const c_void;
type CuResult = c_int;
type CuDevice = c_int;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> HModule;
    fn GetProcAddress(hModule: HModule, lpProcName: *const c_char) -> FarProc;
    fn FreeLibrary(hLibModule: HModule) -> c_int;
}

type FnCuInit = unsafe extern "system" fn(flags: c_uint) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "system" fn(driver_version: *mut c_int) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(count: *mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(device: *mut CuDevice, ordinal: c_int) -> CuResult;
type FnCuDeviceGetName =
    unsafe extern "system" fn(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
type FnCuDeviceTotalMemV2 =
    unsafe extern "system" fn(bytes: *mut usize, dev: CuDevice) -> CuResult;

/// Information about a discovered CUDA device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub total_mem_bytes: usize,
}

/// Dynamic handle to `nvcuda.dll` (and optionally `cublas64_12.dll`).
pub struct CudaLoader {
    nvcuda: HModule,
    cublas: HModule,
    cu_init: FnCuInit,
    cu_driver_get_version: FnCuDriverGetVersion,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_total_mem: FnCuDeviceTotalMemV2,
}

unsafe impl Send for CudaLoader {}
unsafe impl Sync for CudaLoader {}

impl Drop for CudaLoader {
    fn drop(&mut self) {
        unsafe {
            if !self.cublas.is_null() {
                FreeLibrary(self.cublas);
            }
            if !self.nvcuda.is_null() {
                FreeLibrary(self.nvcuda);
            }
        }
    }
}

unsafe fn load_sym<T>(module: HModule, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).map_err(|e| e.to_string())?;
    let proc = GetProcAddress(module, c_name.as_ptr());
    if proc.is_null() {
        return Err(format!("Failed to resolve symbol: {name}"));
    }
    Ok(std::mem::transmute_copy(&proc))
}

impl CudaLoader {
    /// Dynamically load `nvcuda.dll` and initialize the CUDA driver API.
    pub fn load() -> Result<Self, String> {
        let nvcuda_name = CString::new("nvcuda.dll").unwrap();
        let nvcuda = unsafe { LoadLibraryA(nvcuda_name.as_ptr()) };
        if nvcuda.is_null() {
            return Err("Failed to load nvcuda.dll".to_string());
        }

        let cublas_name = CString::new("cublas64_12.dll").unwrap();
        let cublas = unsafe { LoadLibraryA(cublas_name.as_ptr()) };

        let loader = unsafe {
            Self {
                nvcuda,
                cublas,
                cu_init: load_sym(nvcuda, "cuInit")?,
                cu_driver_get_version: load_sym(nvcuda, "cuDriverGetVersion")?,
                cu_device_get_count: load_sym(nvcuda, "cuDeviceGetCount")?,
                cu_device_get: load_sym(nvcuda, "cuDeviceGet")?,
                cu_device_get_name: load_sym(nvcuda, "cuDeviceGetName")?,
                cu_device_total_mem: load_sym(nvcuda, "cuDeviceTotalMem_v2")?,
            }
        };

        let rc = unsafe { (loader.cu_init)(0) };
        if rc != 0 {
            return Err(format!("cuInit(0) failed with error code {rc}"));
        }
        Ok(loader)
    }

    /// Return whether `cublas64_12.dll` was also loaded.
    pub fn cublas_available(&self) -> bool {
        !self.cublas.is_null()
    }

    /// Return the CUDA driver version (e.g. 12060 for CUDA 12.6).
    pub fn driver_version(&self) -> Result<i32, String> {
        let mut ver: c_int = 0;
        let rc = unsafe { (self.cu_driver_get_version)(&mut ver) };
        if rc != 0 {
            return Err(format!("cuDriverGetVersion failed: {rc}"));
        }
        Ok(ver)
    }

    /// Enumerate all CUDA-capable devices visible to the driver.
    pub fn enumerate_devices(&self) -> Result<Vec<CudaDeviceInfo>, String> {
        let mut count: c_int = 0;
        let rc = unsafe { (self.cu_device_get_count)(&mut count) };
        if rc != 0 {
            return Err(format!("cuDeviceGetCount failed: {rc}"));
        }

        let mut devices = Vec::with_capacity(count.max(0) as usize);
        for ordinal in 0..count {
            let mut dev: CuDevice = 0;
            let rc = unsafe { (self.cu_device_get)(&mut dev, ordinal) };
            if rc != 0 {
                return Err(format!("cuDeviceGet({ordinal}) failed: {rc}"));
            }

            let mut name_buf = [0 as c_char; 256];
            let rc = unsafe {
                (self.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as c_int, dev)
            };
            if rc != 0 {
                return Err(format!("cuDeviceGetName({ordinal}) failed: {rc}"));
            }
            let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string();

            let mut total_mem: usize = 0;
            let rc = unsafe { (self.cu_device_total_mem)(&mut total_mem, dev) };
            if rc != 0 {
                return Err(format!("cuDeviceTotalMem_v2({ordinal}) failed: {rc}"));
            }

            devices.push(CudaDeviceInfo {
                ordinal,
                name,
                total_mem_bytes: total_mem,
            });
        }
        Ok(devices)
    }

    /// Return raw `nvcuda.dll` module handle (for sibling CUDA modules).
    pub fn nvcuda_handle(&self) -> *mut c_void {
        if self.nvcuda.is_null() {
            ptr::null_mut()
        } else {
            self.nvcuda
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enumerate_cuda_devices() {
        let loader = CudaLoader::load().expect("nvcuda.dll should load and cuInit should succeed");
        let version = loader.driver_version().expect("cuDriverGetVersion should succeed");
        assert!(version > 0, "Expected positive CUDA driver version, got {version}");

        let devices = loader
            .enumerate_devices()
            .expect("cuDeviceGetCount/Get should succeed");
        assert!(!devices.is_empty(), "Expected at least 1 CUDA device");
        for dev in &devices {
            assert!(!dev.name.is_empty(), "Device name should not be empty");
            assert!(dev.total_mem_bytes > 0, "Device VRAM should be > 0");
        }
    }
}
