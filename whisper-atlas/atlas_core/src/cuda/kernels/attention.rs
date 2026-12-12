//! ATLAS-194: Native CUDA Causal Softmax & GQA Attention kernel.
//!
//! Executes scaled dot-product causal attention with GQA head mapping
//! (`kv_h = q_h / (n_heads / n_kv_heads)`) on the GPU via PTX.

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

/// PTX 7.0 kernel for GQA causal attention:
/// One thread per `(qi, q_head)` pair, iterates over `ki in 0..=pos_offset+qi`,
/// computes scaled dot-product, causal softmax, and weighted V sum.
const GQA_ATTENTION_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry gqa_causal_attn(
    .param .u64 q_ptr,
    .param .u64 k_ptr,
    .param .u64 v_ptr,
    .param .u64 out_ptr,
    .param .u32 seq_q,
    .param .u32 seq_kv,
    .param .u32 n_heads,
    .param .u32 n_kv_heads,
    .param .u32 head_dim,
    .param .u32 pos_offset,
    .param .f32 scale
) {
    .reg .pred %p<6>;
    .reg .b32 %r<24>;
    .reg .f32 %f<16>;
    .reg .b64 %rd<16>;

    mov.u32 %r1, %ctaid.x;   // qi
    mov.u32 %r2, %tid.x;     // q_head
    ld.param.u32 %r3, [seq_q];
    ld.param.u32 %r4, [n_heads];
    setp.ge.u32 %p1, %r1, %r3;
    setp.ge.u32 %p2, %r2, %r4;
    or.pred %p3, %p1, %p2;
    @%p3 bra DONE;

    ld.param.u32 %r5, [n_kv_heads];
    ld.param.u32 %r6, [head_dim];
    ld.param.u32 %r7, [seq_kv];
    ld.param.u32 %r8, [pos_offset];
    ld.param.f32 %f1, [scale];

    // group_size = n_heads / n_kv_heads; kv_h = q_head / group_size
    div.u32 %r9, %r4, %r5;
    div.u32 %r10, %r2, %r9;

    // max_k = min(pos_offset + qi + 1, seq_kv)
    add.u32 %r11, %r8, %r1;
    add.u32 %r11, %r11, 1;
    min.u32 %r11, %r11, %r7;

    ld.param.u64 %rd1, [q_ptr];
    ld.param.u64 %rd2, [k_ptr];
    ld.param.u64 %rd3, [v_ptr];
    ld.param.u64 %rd4, [out_ptr];

    // q_base = (qi * n_heads + q_head) * head_dim
    mad.lo.u32 %r12, %r1, %r4, %r2;
    mul.lo.u32 %r12, %r12, %r6;
    mul.wide.u32 %rd5, %r12, 4;
    add.s64 %rd6, %rd1, %rd5; // &q[q_base]
    add.s64 %rd7, %rd4, %rd5; // &out[q_base]

    // Pass 1: find max_score
    mov.f32 %f2, 0fFF800000; // -inf
    mov.u32 %r13, 0;         // ki = 0
LOOP_MAX:
    setp.ge.u32 %p4, %r13, %r11;
    @%p4 bra END_MAX;

    mad.lo.u32 %r14, %r13, %r5, %r10;
    mul.lo.u32 %r14, %r14, %r6;
    mul.wide.u32 %rd8, %r14, 4;
    add.s64 %rd9, %rd2, %rd8; // &k[k_base]

    mov.f32 %f3, 0f00000000; // dot = 0
    mov.u32 %r15, 0;         // d = 0
DOT_MAX:
    setp.ge.u32 %p5, %r15, %r6;
    @%p5 bra END_DOT_MAX;
    mul.wide.u32 %rd10, %r15, 4;
    add.s64 %rd11, %rd6, %rd10;
    add.s64 %rd12, %rd9, %rd10;
    ld.global.f32 %f4, [%rd11];
    ld.global.f32 %f5, [%rd12];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r15, %r15, 1;
    bra DOT_MAX;
END_DOT_MAX:
    mul.f32 %f3, %f3, %f1;
    max.f32 %f2, %f2, %f3;
    add.u32 %r13, %r13, 1;
    bra LOOP_MAX;
END_MAX:

    // Pass 2: sum_exp
    mov.f32 %f6, 0f00000000; // sum_exp = 0
    mov.u32 %r13, 0;
LOOP_SUM:
    setp.ge.u32 %p4, %r13, %r11;
    @%p4 bra END_SUM;

    mad.lo.u32 %r14, %r13, %r5, %r10;
    mul.lo.u32 %r14, %r14, %r6;
    mul.wide.u32 %rd8, %r14, 4;
    add.s64 %rd9, %rd2, %rd8;

    mov.f32 %f3, 0f00000000;
    mov.u32 %r15, 0;
DOT_SUM:
    setp.ge.u32 %p5, %r15, %r6;
    @%p5 bra END_DOT_SUM;
    mul.wide.u32 %rd10, %r15, 4;
    add.s64 %rd11, %rd6, %rd10;
    add.s64 %rd12, %rd9, %rd10;
    ld.global.f32 %f4, [%rd11];
    ld.global.f32 %f5, [%rd12];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r15, %r15, 1;
    bra DOT_SUM;
END_DOT_SUM:
    mul.f32 %f3, %f3, %f1;
    sub.f32 %f3, %f3, %f2;
    // exp(x) = ex2(x * log2(e))
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f7, %f3;
    add.f32 %f6, %f6, %f7;
    add.u32 %r13, %r13, 1;
    bra LOOP_SUM;
END_SUM:

    rcp.approx.f32 %f8, %f6; // inv_sum

    // Pass 3: for each d in 0..head_dim, accumulate weighted V
    mov.u32 %r15, 0;
LOOP_D:
    setp.ge.u32 %p5, %r15, %r6;
    @%p5 bra DONE;
    mov.f32 %f9, 0f00000000; // acc = 0
    mov.u32 %r13, 0;
LOOP_V:
    setp.ge.u32 %p4, %r13, %r11;
    @%p4 bra STORE_D;

    mad.lo.u32 %r14, %r13, %r5, %r10;
    mul.lo.u32 %r14, %r14, %r6;
    mul.wide.u32 %rd8, %r14, 4;
    add.s64 %rd9, %rd2, %rd8;  // &k[k_base]
    add.s64 %rd13, %rd3, %rd8; // &v[k_base]

    mov.f32 %f3, 0f00000000;
    mov.u32 %r16, 0;
DOT_V:
    setp.ge.u32 %p1, %r16, %r6;
    @%p1 bra END_DOT_V;
    mul.wide.u32 %rd10, %r16, 4;
    add.s64 %rd11, %rd6, %rd10;
    add.s64 %rd12, %rd9, %rd10;
    ld.global.f32 %f4, [%rd11];
    ld.global.f32 %f5, [%rd12];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r16, %r16, 1;
    bra DOT_V;
END_DOT_V:
    mul.f32 %f3, %f3, %f1;
    sub.f32 %f3, %f3, %f2;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f7, %f3;
    mul.f32 %f7, %f7, %f8; // prob

    mul.wide.u32 %rd14, %r15, 4;
    add.s64 %rd15, %rd13, %rd14;
    ld.global.f32 %f10, [%rd15];
    fma.rn.f32 %f9, %f7, %f10, %f9;
    add.u32 %r13, %r13, 1;
    bra LOOP_V;
STORE_D:
    mul.wide.u32 %rd14, %r15, 4;
    add.s64 %rd15, %rd7, %rd14;
    st.global.f32 [%rd15], %f9;
    add.u32 %r15, %r15, 1;
    bra LOOP_D;
DONE:
    ret;
}
"#;

#[allow(clippy::too_many_arguments)]
pub fn cuda_gqa_causal_attention(
    _ctx: &CudaContext,
    stream: &CudaStream,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: u32,
    seq_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    out: &mut [f32],
) -> Result<(), CudaError> {
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> i32;
    type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> i32;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> i32;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> i32;

    let module = PtxModule::from_ptx(GQA_ATTENTION_PTX)?;
    let func = module.get_function("gqa_causal_attn")?;

    unsafe {
        let mem_alloc: FnCuMemAlloc = std::mem::transmute(mem_api::sym(c"cuMemAlloc_v2"));
        let mem_free: FnCuMemFree = std::mem::transmute(mem_api::sym(c"cuMemFree_v2"));
        let htod: FnCuMemcpyHtoD = std::mem::transmute(mem_api::sym(c"cuMemcpyHtoD_v2"));
        let dtoh: FnCuMemcpyDtoH = std::mem::transmute(mem_api::sym(c"cuMemcpyDtoH_v2"));

        let q_bytes = std::mem::size_of_val(q);
        let k_bytes = std::mem::size_of_val(k);
        let v_bytes = std::mem::size_of_val(v);
        let out_bytes = std::mem::size_of_val(out);

        let (mut d_q, mut d_k, mut d_v, mut d_out) = (0_u64, 0_u64, 0_u64, 0_u64);
        assert_eq!(mem_alloc(&mut d_q, q_bytes), CUDA_SUCCESS);
        assert_eq!(mem_alloc(&mut d_k, k_bytes), CUDA_SUCCESS);
        assert_eq!(mem_alloc(&mut d_v, v_bytes), CUDA_SUCCESS);
        assert_eq!(mem_alloc(&mut d_out, out_bytes), CUDA_SUCCESS);

        assert_eq!(htod(d_q, q.as_ptr() as *const c_void, q_bytes), CUDA_SUCCESS);
        assert_eq!(htod(d_k, k.as_ptr() as *const c_void, k_bytes), CUDA_SUCCESS);
        assert_eq!(htod(d_v, v.as_ptr() as *const c_void, v_bytes), CUDA_SUCCESS);

        let mut sq = seq_q;
        let mut skv = seq_kv;
        let mut nh = n_heads;
        let mut nkvh = n_kv_heads;
        let mut hd = head_dim;
        let mut po = pos_offset;
        let mut scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut params = [
            &mut d_q as *mut u64 as *mut c_void,
            &mut d_k as *mut u64 as *mut c_void,
            &mut d_v as *mut u64 as *mut c_void,
            &mut d_out as *mut u64 as *mut c_void,
            &mut sq as *mut u32 as *mut c_void,
            &mut skv as *mut u32 as *mut c_void,
            &mut nh as *mut u32 as *mut c_void,
            &mut nkvh as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut po as *mut u32 as *mut c_void,
            &mut scale as *mut f32 as *mut c_void,
        ];

        module.launch(func, (seq_q, 1, 1), (n_heads, 1, 1), 0, Some(stream), &mut params)?;
        stream.synchronize()?;

        assert_eq!(dtoh(out.as_mut_ptr() as *mut c_void, d_out, out_bytes), CUDA_SUCCESS);

        let _ = mem_free(d_q);
        let _ = mem_free(d_k);
        let _ = mem_free(d_v);
        let _ = mem_free(d_out);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::gqa_causal_attention;

    #[test]
    fn cuda_gqa_matches_cpu_reference_within_1e4() {
        let drv = CudaDriver::load().expect("CUDA driver must load");
        let ctx = CudaContext::new(Arc::clone(&drv), 0).expect("CUDA context");
        let stream = ctx.create_stream().expect("CUDA stream");

        let seq_q = 2;
        let seq_kv = 2;
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 2;

        let q = vec![
            1.0, 0.0,  0.0, 1.0,  1.0, 1.0,  -1.0, 0.5,
            0.5, -0.5, 1.0, 0.0,  0.0, 1.0,  0.2, 0.8,
        ];
        let k = vec![
            1.0, 0.0,  0.0, 1.0,
            0.0, 1.0,  1.0, 0.0,
        ];
        let v = vec![
            1.0, 2.0,  3.0, 4.0,
            5.0, 6.0,  7.0, 8.0,
        ];

        let mut cpu_out = vec![0.0_f32; q.len()];
        gqa_causal_attention(&q, &k, &v, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, 0, &mut cpu_out)
            .expect("CPU GQA");

        let mut gpu_out = vec![0.0_f32; q.len()];
        cuda_gqa_causal_attention(
            &ctx,
            &stream,
            &q,
            &k,
            &v,
            seq_q as u32,
            seq_kv as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            0,
            &mut gpu_out,
        )
        .expect("CUDA GQA");

        for (i, (c, g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!((c - g).abs() < 1e-4, "mismatch at {i}: cpu={c}, gpu={g}");
        }
    }
}
