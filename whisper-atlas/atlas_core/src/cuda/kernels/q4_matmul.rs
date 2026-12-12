//! ATLAS-196: Native CUDA Q4_0 dequant-matmul kernel.
//!
//! Executes 4-bit Q4_0 blocks (2-byte f16 scale + 16 bytes of 32 packed nibbles)
//! directly on the RTX 3050 via PTX.

use std::ffi::c_void;
use std::sync::Arc;

use crate::cuda::context::{CudaContext, CudaDriver, CudaError, CudaStream, CUDA_SUCCESS};
use crate::cuda::ptx::{CUdeviceptr, PtxModule};

#[cfg(windows)]
mod mem_api {
    use std::ffi::{c_char, c_void, CStr};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    pub unsafe fn sym(name: &CStr) -> *mut c_void {
        let h = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
        if h.is_null() { std::ptr::null_mut() } else { unsafe { GetProcAddress(h, name.as_ptr()) } }
    }
}

#[cfg(unix)]
mod mem_api {
    use std::ffi::{c_char, c_int, c_void, CStr};

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn sym(name: &CStr) -> *mut c_void {
        let h = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 1) };
        if h.is_null() { std::ptr::null_mut() } else { unsafe { dlsym(h, name.as_ptr()) } }
    }
}

const Q4_0_MATMUL_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry q4_0_matmul(
    .param .u64 a_ptr,
    .param .u64 w_ptr,
    .param .u64 out_ptr,
    .param .u32 m,
    .param .u32 n,
    .param .u32 k
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<20>;
    .reg .f32 %f<10>;
    .reg .b64 %rd<12>;

    mov.u32 %r1, %ctaid.x; // row in 0..m
    mov.u32 %r2, %tid.x;   // col in 0..n
    ld.param.u32 %r3, [m];
    ld.param.u32 %r4, [n];
    setp.ge.u32 %p1, %r1, %r3;
    setp.ge.u32 %p2, %r2, %r4;
    or.pred %p3, %p1, %p2;
    @%p3 bra DONE;

    ld.param.u32 %r5, [k];
    div.u32 %r6, %r5, 32; // num_blocks = k / 32

    ld.param.u64 %rd1, [a_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [out_ptr];

    // a_row = a_ptr + (row * k) * 4
    mul.lo.u32 %r7, %r1, %r5;
    mul.wide.u32 %rd4, %r7, 4;
    add.s64 %rd5, %rd1, %rd4;

    // w_row = w_ptr + (col * num_blocks * 18)
    mul.lo.u32 %r8, %r2, %r6;
    mul.lo.u32 %r8, %r8, 18;
    mul.wide.u32 %rd6, %r8, 1;
    add.s64 %rd7, %rd2, %rd6;

    mov.f32 %f1, 0f00000000; // acc = 0
    mov.u32 %r9, 0;          // blk = 0
LOOP_BLK:
    setp.ge.u32 %p1, %r9, %r6;
    @%p1 bra STORE;

    mul.lo.u32 %r10, %r9, 18;
    mul.wide.u32 %rd8, %r10, 1;
    add.s64 %rd9, %rd7, %rd8; // &block[blk]

    ld.global.u16 %h1, [%rd9];
    cvt.f32.f16 %f2, %h1;     // scale d

    mov.u32 %r11, 0;          // j = 0..16
LOOP_J:
    setp.ge.u32 %p2, %r11, 16;
    @%p2 bra NEXT_BLK;

    add.u32 %r12, %r11, 2;
    mul.wide.u32 %rd10, %r12, 1;
    add.s64 %rd11, %rd9, %rd10;
    ld.global.u8 %r13, [%rd11]; // packed byte

    and.b32 %r14, %r13, 15;     // low nibble
    sub.s32 %r14, %r14, 8;
    cvt.rn.f32.s32 %f3, %r14;
    mul.f32 %f3, %f3, %f2;

    shr.u32 %r15, %r13, 4;      // high nibble
    sub.s32 %r15, %r15, 8;
    cvt.rn.f32.s32 %f4, %r15;
    mul.f32 %f4, %f4, %f2;

    // a indices: blk*32 + j and blk*32 + j + 16
    mul.lo.u32 %r16, %r9, 32;
    add.u32 %r16, %r16, %r11;
    mul.wide.u32 %rd10, %r16, 4;
    add.s64 %rd11, %rd5, %rd10;
    ld.global.f32 %f5, [%rd11];
    fma.rn.f32 %f1, %f5, %f3, %f1;

    add.u32 %r17, %r16, 16;
    mul.wide.u32 %rd10, %r17, 4;
    add.s64 %rd11, %rd5, %rd10;
    ld.global.f32 %f6, [%rd11];
    fma.rn.f32 %f1, %f6, %f4, %f1;

    add.u32 %r11, %r11, 1;
    bra LOOP_J;

NEXT_BLK:
    add.u32 %r9, %r9, 1;
    bra LOOP_BLK;

STORE:
    mad.lo.u32 %r18, %r1, %r4, %r2;
    mul.wide.u32 %rd10, %r18, 4;
    add.s64 %rd11, %rd3, %rd10;
    st.global.f32 [%rd11], %f1;
DONE:
    ret;
}
"#;

pub fn cuda_q4_0_matmul(
    _ctx: &CudaContext,
    stream: &CudaStream,
    a: &[f32],
    w_q4_0: &[u8],
    m: u32,
    n: u32,
    k: u32,
    out: &mut [f32],
) -> Result<(), CudaError> {
    assert_eq!(k % 32, 0, "k must be a multiple of 32");
    assert_eq!(a.len(), (m * k) as usize);
    assert_eq!(w_q4_0.len(), (n * (k / 32) * 18) as usize);
    assert_eq!(out.len(), (m * n) as usize);

    type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> i32;
    type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> i32;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> i32;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> i32;

    let module = PtxModule::from_ptx(Q4_0_MATMUL_PTX)?;
    let func = module.get_function("q4_0_matmul")?;

    unsafe {
        let mem_alloc: FnCuMemAlloc = std::mem::transmute(mem_api::sym(c"cuMemAlloc_v2"));
        let mem_free: FnCuMemFree = std::mem::transmute(mem_api::sym(c"cuMemFree_v2"));
        let htod: FnCuMemcpyHtoD = std::mem::transmute(mem_api::sym(c"cuMemcpyHtoD_v2"));
        let dtoh: FnCuMemcpyDtoH = std::mem::transmute(mem_api::sym(c"cuMemcpyDtoH_v2"));

        let a_bytes = std::mem::size_of_val(a);
        let w_bytes = w_q4_0.len();
        let out_bytes = std::mem::size_of_val(out);

        let (mut d_a, mut d_w, mut d_out) = (0_u64, 0_u64, 0_u64);
        assert_eq!(mem_alloc(&mut d_a, a_bytes), CUDA_SUCCESS);
        assert_eq!(mem_alloc(&mut d_w, w_bytes), CUDA_SUCCESS);
        assert_eq!(mem_alloc(&mut d_out, out_bytes), CUDA_SUCCESS);

        assert_eq!(htod(d_a, a.as_ptr() as *const c_void, a_bytes), CUDA_SUCCESS);
        assert_eq!(htod(d_w, w_q4_0.as_ptr() as *const c_void, w_bytes), CUDA_SUCCESS);

        let (mut m_arg, mut n_arg, mut k_arg) = (m, n, k);
        let mut params = [
            &mut d_a as *mut u64 as *mut c_void,
            &mut d_w as *mut u64 as *mut c_void,
            &mut d_out as *mut u64 as *mut c_void,
            &mut m_arg as *mut u32 as *mut c_void,
            &mut n_arg as *mut u32 as *mut c_void,
            &mut k_arg as *mut u32 as *mut c_void,
        ];

        module.launch(func, (m, 1, 1), (n, 1, 1), 0, Some(stream), &mut params)?;
        stream.synchronize()?;

        assert_eq!(dtoh(out.as_mut_ptr() as *mut c_void, d_out, out_bytes), CUDA_SUCCESS);

        let _ = mem_free(d_a);
        let _ = mem_free(d_w);
        let _ = mem_free(d_out);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::f16_to_f32;

    #[test]
    fn cuda_q4_0_matmul_matches_dequant_reference_on_rtx_3050() {
        let drv = CudaDriver::load().expect("CUDA driver must load");
        let ctx = CudaContext::new(Arc::clone(&drv), 0).expect("CUDA context");
        let stream = ctx.create_stream().expect("CUDA stream");

        let m = 2_u32;
        let n = 3_u32;
        let k = 32_u32;

        let a: Vec<f32> = (0..(m * k)).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
        // 3 rows of 1 Q4_0 block each (18 bytes per block)
        let mut w_q4_0 = Vec::with_capacity((n * 18) as usize);
        let scale_f16: u16 = 0x3C00; // 1.0 in IEEE 754 f16
        for row in 0..n {
            w_q4_0.extend_from_slice(&scale_f16.to_le_bytes());
            for j in 0..16_u8 {
                let lo = (j + row as u8) & 0x0F;
                let hi = (15 - j) & 0x0F;
                w_q4_0.push(lo | (hi << 4));
            }
        }

        // CPU dequantized reference
        let mut ref_out = vec![0.0_f32; (m * n) as usize];
        for r in 0..m as usize {
            for c in 0..n as usize {
                let blk = &w_q4_0[c * 18..(c + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut acc = 0.0_f32;
                for j in 0..16 {
                    let b = blk[2 + j];
                    let q0 = ((b & 0x0F) as i32 - 8) as f32 * d;
                    let q1 = ((b >> 4) as i32 - 8) as f32 * d;
                    acc += a[r * 32 + j] * q0 + a[r * 32 + j + 16] * q1;
                }
                ref_out[r * n as usize + c] = acc;
            }
        }

        let mut gpu_out = vec![0.0_f32; (m * n) as usize];
        cuda_q4_0_matmul(&ctx, &stream, &a, &w_q4_0, m, n, k, &mut gpu_out).expect("CUDA Q4_0 matmul");

        for (i, (r, g)) in ref_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!((r - g).abs() < 1e-3, "mismatch at {i}: ref={r}, gpu={g}");
        }
    }
}
