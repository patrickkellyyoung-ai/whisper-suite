//! ATLAS-190: PTX kernel loader & launcher in Rust (`cuModuleLoadData` + `cuLaunchKernel`).

use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;

use super::context::{CudaContext, CudaDriver, CudaError, CudaStream, CUresult, CUDA_SUCCESS};

pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUdeviceptr = u64;

#[cfg(windows)]
mod sym_loader {
    use std::ffi::{c_char, c_void, CStr};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    pub unsafe fn get_cuda_sym(name: &CStr) -> *mut c_void {
        let h = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
        if h.is_null() {
            return std::ptr::null_mut();
        }
        unsafe { GetProcAddress(h, name.as_ptr()) }
    }
}

#[cfg(unix)]
mod sym_loader {
    use std::ffi::{c_char, c_int, c_void, CStr};

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn get_cuda_sym(name: &CStr) -> *mut c_void {
        let h = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 1) };
        if h.is_null() {
            return std::ptr::null_mut();
        }
        unsafe { dlsym(h, name.as_ptr()) }
    }
}

type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    u32, u32, u32,
    u32, u32, u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;

pub struct PtxModule {
    raw: CUmodule,
    unload_fn: FnCuModuleUnload,
    get_fn: FnCuModuleGetFunction,
    launch_fn: FnCuLaunchKernel,
}

impl PtxModule {
    pub fn from_ptx(ptx_src: &str) -> Result<Self, CudaError> {
        let c_ptx = CString::new(ptx_src)
            .map_err(|e| CudaError::DriverLoadFailed(format!("interior NUL in PTX: {e}")))?;
        unsafe {
            macro_rules! load_sym {
                ($cname:expr, $sname:expr, $ty:ty) => {{
                    let p = sym_loader::get_cuda_sym($cname);
                    if p.is_null() {
                        return Err(CudaError::SymbolMissing($sname));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }

            let load_data = load_sym!(c"cuModuleLoadData", "cuModuleLoadData", FnCuModuleLoadData);
            let unload_fn = load_sym!(c"cuModuleUnload", "cuModuleUnload", FnCuModuleUnload);
            let get_fn = load_sym!(c"cuModuleGetFunction", "cuModuleGetFunction", FnCuModuleGetFunction);
            let launch_fn = load_sym!(c"cuLaunchKernel", "cuLaunchKernel", FnCuLaunchKernel);

            let mut module: CUmodule = std::ptr::null_mut();
            let rc = load_data(&mut module, c_ptx.as_ptr() as *const c_void);
            if rc != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed {
                    fn_name: "cuModuleLoadData",
                    code: rc,
                });
            }
            Ok(Self {
                raw: module,
                unload_fn,
                get_fn,
                launch_fn,
            })
        }
    }

    pub fn get_function(&self, name: &str) -> Result<CUfunction, CudaError> {
        let c_name = CString::new(name)
            .map_err(|e| CudaError::DriverLoadFailed(format!("invalid fn name: {e}")))?;
        let mut func: CUfunction = std::ptr::null_mut();
        let rc = unsafe { (self.get_fn)(&mut func, self.raw, c_name.as_ptr()) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::DriverCallFailed {
                fn_name: "cuModuleGetFunction",
                code: rc,
            });
        }
        Ok(func)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: Option<&CudaStream>,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let stream_ptr = stream.map_or(std::ptr::null_mut(), |s| s.raw());
        let rc = unsafe {
            (self.launch_fn)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream_ptr,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::DriverCallFailed {
                fn_name: "cuLaunchKernel",
                code: rc,
            });
        }
        Ok(())
    }
}

impl Drop for PtxModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.unload_fn)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
    type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;

    const VEC_ADD_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry vec_add(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 c_ptr,
    .param .u32 n
) {
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r2, [n];
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra DONE;

    cvta.to.global.u64 %rd1, %rd0;
    ld.param.u64 %rd2, [a_ptr];
    ld.param.u64 %rd3, [b_ptr];
    ld.param.u64 %rd4, [c_ptr];
    mul.wide.u32 %rd5, %r4, 4;
    add.s64 %rd6, %rd2, %rd5;
    add.s64 %rd7, %rd3, %rd5;
    add.s64 %rd8, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd8], %f3;
DONE:
    ret;
}
"#;

    #[test]
    fn vec_add_ptx_smoke_on_rtx_3050() {
        let drv = CudaDriver::load().expect("CUDA driver must load");
        let _ctx = CudaContext::new(Arc::clone(&drv), 0).expect("CUDA context");
        let stream = _ctx.create_stream().expect("CUDA stream");

        let module = PtxModule::from_ptx(VEC_ADD_PTX).expect("cuModuleLoadData failed");
        let func = module.get_function("vec_add").expect("cuModuleGetFunction failed");

        unsafe {
            let mem_alloc: FnCuMemAlloc = std::mem::transmute(sym_loader::get_cuda_sym(c"cuMemAlloc_v2"));
            let mem_free: FnCuMemFree = std::mem::transmute(sym_loader::get_cuda_sym(c"cuMemFree_v2"));
            let htod: FnCuMemcpyHtoD = std::mem::transmute(sym_loader::get_cuda_sym(c"cuMemcpyHtoD_v2"));
            let dtoh: FnCuMemcpyDtoH = std::mem::transmute(sym_loader::get_cuda_sym(c"cuMemcpyDtoH_v2"));

            let n: u32 = 16;
            let bytes = (n as usize) * 4;
            let a_host: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let b_host: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
            let mut c_host = vec![0.0_f32; n as usize];

            let (mut d_a, mut d_b, mut d_c) = (0_u64, 0_u64, 0_u64);
            assert_eq!(mem_alloc(&mut d_a, bytes), CUDA_SUCCESS);
            assert_eq!(mem_alloc(&mut d_b, bytes), CUDA_SUCCESS);
            assert_eq!(mem_alloc(&mut d_c, bytes), CUDA_SUCCESS);

            assert_eq!(htod(d_a, a_host.as_ptr() as *const c_void, bytes), CUDA_SUCCESS);
            assert_eq!(htod(d_b, b_host.as_ptr() as *const c_void, bytes), CUDA_SUCCESS);

            let mut n_arg = n;
            let mut params = [
                &mut d_a as *mut u64 as *mut c_void,
                &mut d_b as *mut u64 as *mut c_void,
                &mut d_c as *mut u64 as *mut c_void,
                &mut n_arg as *mut u32 as *mut c_void,
            ];
            module
                .launch(func, (1, 1, 1), (n, 1, 1), 0, Some(&stream), &mut params)
                .expect("cuLaunchKernel failed");
            stream.synchronize().expect("stream sync failed");

            assert_eq!(dtoh(c_host.as_mut_ptr() as *mut c_void, d_c, bytes), CUDA_SUCCESS);
            for i in 0..n as usize {
                assert!((c_host[i] - (a_host[i] + b_host[i])).abs() < 1e-6);
            }

            let _ = mem_free(d_a);
            let _ = mem_free(d_b);
            let _ = mem_free(d_c);
        }
    }
}
