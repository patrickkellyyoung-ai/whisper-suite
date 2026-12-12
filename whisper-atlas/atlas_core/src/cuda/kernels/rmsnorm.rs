//! Native CUDA RMSNorm PTX kernel (`rmsnorm_f32`) and CPU reference.

use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr;

type HModule = *mut c_void;
type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> HModule;
    fn GetProcAddress(hModule: HModule, lpProcName: *const c_char) -> *const c_void;
    fn FreeLibrary(hLibModule: HModule) -> c_int;
}

const RMSNORM_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry rmsnorm_f32(
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols,
    .param .f32 param_eps
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .f32 %f<12>;
    .reg .b64 %rd<12>;

    ld.param.u64 %rd1, [param_x];
    ld.param.u64 %rd2, [param_w];
    ld.param.u64 %rd3, [param_y];
    ld.param.u32 %r1, [param_rows];
    ld.param.u32 %r2, [param_cols];
    ld.param.f32 %f1, [param_eps];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    mul.lo.s32 %r7, %r6, %r2;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r8, 0;

LOOP_SUM:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra END_SUM;
    add.s32 %r9, %r7, %r8;
    cvt.u64.u32 %rd4, %r9;
    mul.wide.u32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.s32 %r8, %r8, 1;
    bra LOOP_SUM;

END_SUM:
    cvt.rn.f32.u32 %f4, %r2;
    div.rn.f32 %f5, %f2, %f4;
    add.f32 %f6, %f5, %f1;
    rsqrt.approx.f32 %f7, %f6;

    mov.u32 %r8, 0;
LOOP_NORM:
    setp.ge.u32 %p3, %r8, %r2;
    @%p3 bra DONE;
    add.s32 %r9, %r7, %r8;
    mul.wide.u32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    ld.global.f32 %f8, [%rd6];

    mul.wide.u32 %rd7, %r8, 4;
    add.s64 %rd8, %rd2, %rd7;
    ld.global.f32 %f9, [%rd8];

    mul.f32 %f10, %f8, %f7;
    mul.f32 %f11, %f10, %f9;

    add.s64 %rd9, %rd3, %rd5;
    st.global.f32 [%rd9], %f11;

    add.s32 %r8, %r8, 1;
    bra LOOP_NORM;

DONE:
    ret;
}
"#;

unsafe fn sym<T>(m: HModule, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|e| e.to_string())?;
    let p = GetProcAddress(m, c.as_ptr());
    if p.is_null() {
        return Err(format!("Missing CUDA symbol: {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

/// CPU reference implementation of RMSNorm.
pub fn cpu_rmsnorm_f32(x: &[f32], weight: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * cols);
    assert_eq!(weight.len(), cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (cols as f32);
        let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
        for c in 0..cols {
            out[r * cols + c] = row[c] * inv_rms * weight[c];
        }
    }
    out
}

/// Execute RMSNorm on the first CUDA device using the embedded PTX kernel.
pub fn cuda_rmsnorm_f32(
    x: &[f32],
    weight: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<Vec<f32>, String> {
    if x.len() != rows * cols {
        return Err("x length mismatch".to_string());
    }
    if weight.len() != cols {
        return Err("weight length mismatch".to_string());
    }
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }

    let lib_name = CString::new("nvcuda.dll").unwrap();
    let nvcuda = unsafe { LoadLibraryA(lib_name.as_ptr()) };
    if nvcuda.is_null() {
        return Err("Failed to load nvcuda.dll".to_string());
    }

    let result = unsafe {
        let cu_init: extern "system" fn(c_uint) -> CuResult = sym(nvcuda, "cuInit")?;
        let cu_device_get: extern "system" fn(*mut CuDevice, c_int) -> CuResult =
            sym(nvcuda, "cuDeviceGet")?;
        let cu_ctx_create: extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult =
            sym(nvcuda, "cuCtxCreate_v2")?;
        let cu_ctx_destroy: extern "system" fn(CuContext) -> CuResult =
            sym(nvcuda, "cuCtxDestroy_v2")?;
        let cu_module_load_data: extern "system" fn(*mut CuModule, *const c_void) -> CuResult =
            sym(nvcuda, "cuModuleLoadData")?;
        let cu_module_unload: extern "system" fn(CuModule) -> CuResult =
            sym(nvcuda, "cuModuleUnload")?;
        let cu_module_get_fn: extern "system" fn(
            *mut CuFunction,
            CuModule,
            *const c_char,
        ) -> CuResult = sym(nvcuda, "cuModuleGetFunction")?;
        let cu_mem_alloc: extern "system" fn(*mut CuDevicePtr, usize) -> CuResult =
            sym(nvcuda, "cuMemAlloc_v2")?;
        let cu_mem_free: extern "system" fn(CuDevicePtr) -> CuResult =
            sym(nvcuda, "cuMemFree_v2")?;
        let cu_memcpy_htod: extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult =
            sym(nvcuda, "cuMemcpyHtoD_v2")?;
        let cu_memcpy_dtoh: extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult =
            sym(nvcuda, "cuMemcpyDtoH_v2")?;
        let cu_launch_kernel: extern "system" fn(
            CuFunction,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CuResult = sym(nvcuda, "cuLaunchKernel")?;
        let cu_ctx_sync: extern "system" fn() -> CuResult = sym(nvcuda, "cuCtxSynchronize")?;

        if cu_init(0) != 0 {
            return Err("cuInit failed".to_string());
        }
        let mut dev: CuDevice = 0;
        if cu_device_get(&mut dev, 0) != 0 {
            return Err("cuDeviceGet(0) failed".to_string());
        }
        let mut ctx: CuContext = ptr::null_mut();
        if cu_ctx_create(&mut ctx, 0, dev) != 0 {
            return Err("cuCtxCreate_v2 failed".to_string());
        }

        let ptx_c = CString::new(RMSNORM_PTX).unwrap();
        let mut module: CuModule = ptr::null_mut();
        let rc = cu_module_load_data(&mut module, ptx_c.as_ptr() as *const c_void);
        if rc != 0 {
            cu_ctx_destroy(ctx);
            return Err(format!("cuModuleLoadData failed: {rc}"));
        }

        let fn_name = CString::new("rmsnorm_f32").unwrap();
        let mut func: CuFunction = ptr::null_mut();
        let rc = cu_module_get_fn(&mut func, module, fn_name.as_ptr());
        if rc != 0 {
            cu_module_unload(module);
            cu_ctx_destroy(ctx);
            return Err(format!("cuModuleGetFunction failed: {rc}"));
        }

        let x_bytes = std::mem::size_of_val(x);
        let w_bytes = std::mem::size_of_val(weight);
        let mut d_x: CuDevicePtr = 0;
        let mut d_w: CuDevicePtr = 0;
        let mut d_y: CuDevicePtr = 0;
        cu_mem_alloc(&mut d_x, x_bytes);
        cu_mem_alloc(&mut d_w, w_bytes);
        cu_mem_alloc(&mut d_y, x_bytes);

        cu_memcpy_htod(d_x, x.as_ptr() as *const c_void, x_bytes);
        cu_memcpy_htod(d_w, weight.as_ptr() as *const c_void, w_bytes);

        let mut rows_u32 = rows as u32;
        let mut cols_u32 = cols as u32;
        let mut eps_f32 = eps;
        let mut params: [*mut c_void; 6] = [
            (&mut d_x as *mut CuDevicePtr) as *mut c_void,
            (&mut d_w as *mut CuDevicePtr) as *mut c_void,
            (&mut d_y as *mut CuDevicePtr) as *mut c_void,
            (&mut rows_u32 as *mut u32) as *mut c_void,
            (&mut cols_u32 as *mut u32) as *mut c_void,
            (&mut eps_f32 as *mut f32) as *mut c_void,
        ];

        let block_x: u32 = 64;
        let grid_x: u32 = ((rows as u32) + block_x - 1) / block_x;
        let rc = cu_launch_kernel(
            func,
            grid_x,
            1,
            1,
            block_x,
            1,
            1,
            0,
            ptr::null_mut(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != 0 {
            cu_mem_free(d_x);
            cu_mem_free(d_w);
            cu_mem_free(d_y);
            cu_module_unload(module);
            cu_ctx_destroy(ctx);
            return Err(format!("cuLaunchKernel failed: {rc}"));
        }
        cu_ctx_sync();

        let mut out = vec![0.0f32; rows * cols];
        cu_memcpy_dtoh(out.as_mut_ptr() as *mut c_void, d_y, x_bytes);

        cu_mem_free(d_x);
        cu_mem_free(d_w);
        cu_mem_free(d_y);
        cu_module_unload(module);
        cu_ctx_destroy(ctx);
        Ok(out)
    };

    unsafe {
        FreeLibrary(nvcuda);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_rmsnorm_matches_cpu() {
        for &(rows, cols) in &[(4usize, 64usize), (8usize, 128usize)] {
            let x: Vec<f32> = (0..(rows * cols))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
                .collect();
            let w: Vec<f32> = (0..cols).map(|i| 0.5 + ((i % 7) as f32) * 0.1).collect();
            let eps = 1e-5f32;

            let cpu = cpu_rmsnorm_f32(&x, &w, rows, cols, eps);
            let gpu = cuda_rmsnorm_f32(&x, &w, rows, cols, eps)
                .expect("CUDA RMSNorm kernel should execute on GPU");

            assert_eq!(cpu.len(), gpu.len());
            let max_diff = cpu
                .iter()
                .zip(gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "RMSNorm GPU/CPU max_diff={max_diff} exceeded 1e-5 for ({rows}, {cols})"
            );
        }
    }
}
