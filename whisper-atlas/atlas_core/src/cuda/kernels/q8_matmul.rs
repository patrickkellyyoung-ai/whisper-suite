//! Native CUDA Q8_0 dequant-matmul PTX kernel (`q8_matmul_f32`) and CPU reference.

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

const Q8_MATMUL_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry q8_matmul_f32(
    .param .u64 param_x,
    .param .u64 param_scales,
    .param .u64 param_qs,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_k
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .s32 %s<4>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<14>;

    ld.param.u64 %rd1, [param_x];
    ld.param.u64 %rd2, [param_scales];
    ld.param.u64 %rd3, [param_qs];
    ld.param.u64 %rd4, [param_y];
    ld.param.u32 %r1, [param_rows];
    ld.param.u32 %r2, [param_k];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    shr.u32 %r7, %r2, 5;       // num_blocks = k / 32
    mul.lo.s32 %r8, %r6, %r7;  // scale_row_offset = row * num_blocks
    mul.lo.s32 %r9, %r6, %r2;  // qs_row_offset = row * k

    mov.f32 %f1, 0f00000000;   // acc = 0.0
    mov.u32 %r10, 0;           // b = 0

LOOP_BLOCK:
    setp.ge.u32 %p2, %r10, %r7;
    @%p2 bra END_BLOCK;

    add.s32 %r11, %r8, %r10;
    mul.wide.u32 %rd5, %r11, 4;
    add.s64 %rd6, %rd2, %rd5;
    ld.global.f32 %f2, [%rd6]; // scale

    shl.b32 %r12, %r10, 5;     // k_base = b * 32
    mov.f32 %f3, 0f00000000;   // block_acc = 0.0
    mov.u32 %r13, 0;           // i = 0

LOOP_ELEM:
    setp.ge.u32 %p3, %r13, 32;
    @%p3 bra END_ELEM;

    add.s32 %r14, %r12, %r13;  // k_idx = k_base + i
    mul.wide.u32 %rd7, %r14, 4;
    add.s64 %rd8, %rd1, %rd7;
    ld.global.f32 %f4, [%rd8]; // x[k_idx]

    add.s32 %r15, %r9, %r14;   // qs_idx = qs_row_offset + k_idx
    cvt.u64.u32 %rd9, %r15;
    add.s64 %rd10, %rd3, %rd9;
    ld.global.s8 %s1, [%rd10]; // qs[qs_idx] as s32
    cvt.rn.f32.s32 %f5, %s1;   // float(qs)

    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.s32 %r13, %r13, 1;
    bra LOOP_ELEM;

END_ELEM:
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.s32 %r10, %r10, 1;
    bra LOOP_BLOCK;

END_BLOCK:
    mul.wide.u32 %rd11, %r6, 4;
    add.s64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f1;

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

/// CPU reference Q8_0 dequant-matmul: y[r] = sum_b scale[r,b] * sum_{i=0..31} x[b*32+i] * qs[r,b*32+i].
pub fn cpu_q8_matmul_f32(
    x: &[f32],
    scales: &[f32],
    qs: &[i8],
    rows: usize,
    k: usize,
) -> Vec<f32> {
    assert_eq!(k % 32, 0);
    let num_blocks = k / 32;
    assert_eq!(x.len(), k);
    assert_eq!(scales.len(), rows * num_blocks);
    assert_eq!(qs.len(), rows * k);

    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for b in 0..num_blocks {
            let s = scales[r * num_blocks + b];
            let mut block_acc = 0.0f32;
            let base = b * 32;
            for i in 0..32 {
                block_acc += x[base + i] * (qs[r * k + base + i] as f32);
            }
            acc += s * block_acc;
        }
        out[r] = acc;
    }
    out
}

/// Execute Q8_0 dequant-matmul directly on the CUDA GPU without creating F32 weight files.
pub fn cuda_q8_matmul_f32(
    x: &[f32],
    scales: &[f32],
    qs: &[i8],
    rows: usize,
    k: usize,
) -> Result<Vec<f32>, String> {
    if k % 32 != 0 {
        return Err("k must be a multiple of 32".to_string());
    }
    let num_blocks = k / 32;
    if x.len() != k || scales.len() != rows * num_blocks || qs.len() != rows * k {
        return Err("dimension mismatch".to_string());
    }
    if rows == 0 || k == 0 {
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

        let ptx_c = CString::new(Q8_MATMUL_PTX).unwrap();
        let mut module: CuModule = ptr::null_mut();
        let rc = cu_module_load_data(&mut module, ptx_c.as_ptr() as *const c_void);
        if rc != 0 {
            cu_ctx_destroy(ctx);
            return Err(format!("cuModuleLoadData failed: {rc}"));
        }

        let fn_name = CString::new("q8_matmul_f32").unwrap();
        let mut func: CuFunction = ptr::null_mut();
        let rc = cu_module_get_fn(&mut func, module, fn_name.as_ptr());
        if rc != 0 {
            cu_module_unload(module);
            cu_ctx_destroy(ctx);
            return Err(format!("cuModuleGetFunction failed: {rc}"));
        }

        let x_bytes = std::mem::size_of_val(x);
        let s_bytes = std::mem::size_of_val(scales);
        let q_bytes = std::mem::size_of_val(qs);
        let y_bytes = rows * std::mem::size_of::<f32>();

        let mut d_x: CuDevicePtr = 0;
        let mut d_s: CuDevicePtr = 0;
        let mut d_q: CuDevicePtr = 0;
        let mut d_y: CuDevicePtr = 0;
        cu_mem_alloc(&mut d_x, x_bytes);
        cu_mem_alloc(&mut d_s, s_bytes);
        cu_mem_alloc(&mut d_q, q_bytes);
        cu_mem_alloc(&mut d_y, y_bytes);

        cu_memcpy_htod(d_x, x.as_ptr() as *const c_void, x_bytes);
        cu_memcpy_htod(d_s, scales.as_ptr() as *const c_void, s_bytes);
        cu_memcpy_htod(d_q, qs.as_ptr() as *const c_void, q_bytes);

        let mut rows_u32 = rows as u32;
        let mut k_u32 = k as u32;
        let mut params: [*mut c_void; 6] = [
            (&mut d_x as *mut CuDevicePtr) as *mut c_void,
            (&mut d_s as *mut CuDevicePtr) as *mut c_void,
            (&mut d_q as *mut CuDevicePtr) as *mut c_void,
            (&mut d_y as *mut CuDevicePtr) as *mut c_void,
            (&mut rows_u32 as *mut u32) as *mut c_void,
            (&mut k_u32 as *mut u32) as *mut c_void,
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
            cu_mem_free(d_s);
            cu_mem_free(d_q);
            cu_mem_free(d_y);
            cu_module_unload(module);
            cu_ctx_destroy(ctx);
            return Err(format!("cuLaunchKernel failed: {rc}"));
        }
        cu_ctx_sync();

        let mut out = vec![0.0f32; rows];
        cu_memcpy_dtoh(out.as_mut_ptr() as *mut c_void, d_y, y_bytes);

        cu_mem_free(d_x);
        cu_mem_free(d_s);
        cu_mem_free(d_q);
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
    fn test_cuda_q8_matmul_matches_cpu() {
        let rows = 16usize;
        let k = 128usize;
        let num_blocks = k / 32;
        let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let scales: Vec<f32> = (0..(rows * num_blocks))
            .map(|i| 0.01 + ((i % 5) as f32) * 0.005)
            .collect();
        let qs: Vec<i8> = (0..(rows * k))
            .map(|i| (((i * 7 + 3) % 25) as i8) - 12)
            .collect();

        let cpu = cpu_q8_matmul_f32(&x, &scales, &qs, rows, k);
        let gpu = cuda_q8_matmul_f32(&x, &scales, &qs, rows, k)
            .expect("CUDA Q8_0 matmul kernel should execute on GPU");

        assert_eq!(cpu.len(), gpu.len());
        let max_diff = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Q8_0 matmul GPU/CPU max_diff={max_diff} exceeded 1e-4"
        );
    }
}
