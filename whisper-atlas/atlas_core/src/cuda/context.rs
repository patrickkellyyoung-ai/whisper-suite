//! ATLAS-185: CUDA context & stream RAII manager.
//!
//! Safe Rust wrappers for `CUcontext` and `CUstream` with deterministic `Drop` cleanup,
//! dynamically loading `nvcuda.dll` (Windows) / `libcuda.so.1` (Unix) without link-time
//! CUDA toolkit dependencies.

use std::ffi::{c_void, CStr};
use std::fmt;
use std::sync::Arc;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    DriverLoadFailed(String),
    SymbolMissing(&'static str),
    DriverCallFailed { fn_name: &'static str, code: CUresult },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverLoadFailed(msg) => write!(f, "CUDA driver load failed: {msg}"),
            Self::SymbolMissing(sym) => write!(f, "CUDA driver symbol missing: {sym}"),
            Self::DriverCallFailed { fn_name, code } => {
                write!(f, "CUDA driver call {fn_name} failed with code {code}")
            }
        }
    }
}

impl std::error::Error for CudaError {}

#[cfg(windows)]
mod loader {
    use std::ffi::{c_char, c_void};

    pub type HMODULE = *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> HMODULE;
        fn GetProcAddress(hModule: HMODULE, lpProcName: *const c_char) -> *mut c_void;
    }

    pub unsafe fn load_cuda_lib() -> Option<HMODULE> {
        let h = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
        if h.is_null() { None } else { Some(h) }
    }

    pub unsafe fn get_sym(lib: HMODULE, name: &std::ffi::CStr) -> *mut c_void {
        unsafe { GetProcAddress(lib, name.as_ptr()) }
    }
}

#[cfg(unix)]
mod loader {
    use std::ffi::{c_char, c_int, c_void};

    pub type HMODULE = *mut c_void;
    const RTLD_LAZY: c_int = 1;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> HMODULE;
        fn dlsym(handle: HMODULE, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn load_cuda_lib() -> Option<HMODULE> {
        let h = unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY) };
        if h.is_null() { None } else { Some(h) }
    }

    pub unsafe fn get_sym(lib: HMODULE, name: &std::ffi::CStr) -> *mut c_void {
        unsafe { dlsym(lib, name.as_ptr()) }
    }
}

type FnCuInit = unsafe extern "C" fn(u32) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, i32) -> CUresult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type FnCuCtxDestroy = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, u32) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamDestroy = unsafe extern "C" fn(CUstream) -> CUresult;

pub struct CudaDriver {
    cu_init: FnCuInit,
    cu_device_get: FnCuDeviceGet,
    cu_ctx_create: FnCuCtxCreate,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_destroy: FnCuStreamDestroy,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub fn load() -> Result<Arc<Self>, CudaError> {
        unsafe {
            let lib = loader::load_cuda_lib()
                .ok_or_else(|| CudaError::DriverLoadFailed("nvcuda.dll / libcuda.so.1 not found".into()))?;

            macro_rules! sym {
                ($cname:expr, $sname:expr, $ty:ty) => {{
                    let ptr = loader::get_sym(lib, $cname);
                    if ptr.is_null() {
                        return Err(CudaError::SymbolMissing($sname));
                    }
                    std::mem::transmute::<*mut std::ffi::c_void, $ty>(ptr)
                }};
            }

            let drv = Self {
                cu_init: sym!(c"cuInit", "cuInit", FnCuInit),
                cu_device_get: sym!(c"cuDeviceGet", "cuDeviceGet", FnCuDeviceGet),
                cu_ctx_create: sym!(c"cuCtxCreate_v2", "cuCtxCreate_v2", FnCuCtxCreate),
                cu_ctx_destroy: sym!(c"cuCtxDestroy_v2", "cuCtxDestroy_v2", FnCuCtxDestroy),
                cu_stream_create: sym!(c"cuStreamCreate", "cuStreamCreate", FnCuStreamCreate),
                cu_stream_synchronize: sym!(c"cuStreamSynchronize", "cuStreamSynchronize", FnCuStreamSynchronize),
                cu_stream_destroy: sym!(c"cuStreamDestroy_v2", "cuStreamDestroy_v2", FnCuStreamDestroy),
            };

            let rc = (drv.cu_init)(0);
            if rc != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed { fn_name: "cuInit", code: rc });
            }

            Ok(Arc::new(drv))
        }
    }
}

pub struct CudaContext {
    drv: Arc<CudaDriver>,
    raw: CUcontext,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(drv: Arc<CudaDriver>, device_ordinal: i32) -> Result<Self, CudaError> {
        let mut dev: CUdevice = 0;
        let rc = unsafe { (drv.cu_device_get)(&mut dev, device_ordinal) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::DriverCallFailed { fn_name: "cuDeviceGet", code: rc });
        }
        let mut ctx: CUcontext = std::ptr::null_mut();
        let rc = unsafe { (drv.cu_ctx_create)(&mut ctx, 0, dev) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::DriverCallFailed { fn_name: "cuCtxCreate_v2", code: rc });
        }
        Ok(Self { drv, raw: ctx })
    }

    pub fn raw(&self) -> CUcontext {
        self.raw
    }

    pub fn create_stream(&self) -> Result<CudaStream, CudaError> {
        let mut stream: CUstream = std::ptr::null_mut();
        let rc = unsafe { (self.drv.cu_stream_create)(&mut stream, 0) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::DriverCallFailed { fn_name: "cuStreamCreate", code: rc });
        }
        Ok(CudaStream {
            drv: Arc::clone(&self.drv),
            raw: stream,
        })
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.drv.cu_ctx_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct CudaStream {
    drv: Arc<CudaDriver>,
    raw: CUstream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn raw(&self) -> CUstream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        let rc = unsafe { (self.drv.cu_stream_synchronize)(self.raw) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::DriverCallFailed {
                fn_name: "cuStreamSynchronize",
                code: rc,
            });
        }
        Ok(())
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.drv.cu_stream_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_destroy_50_streams_zero_driver_errors() {
        let drv = CudaDriver::load().expect("CUDA driver must load on RTX 3050 host");
        let ctx = CudaContext::new(drv, 0).expect("cuCtxCreate_v2 failed");
        assert!(!ctx.raw().is_null());

        let mut streams = Vec::with_capacity(50);
        for _ in 0..50 {
            let s = ctx.create_stream().expect("cuStreamCreate failed");
            assert!(!s.raw().is_null());
            s.synchronize().expect("cuStreamSynchronize failed");
            streams.push(s);
        }
        assert_eq!(streams.len(), 50);
        drop(streams);
        drop(ctx);
    }
}
