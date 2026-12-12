//! Native CUDA Transformer block assembly (Llama/Qwen2) and golden CPU reference.

use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr;

use crate::cuda::kernels::rmsnorm::{cpu_rmsnorm_f32, cuda_rmsnorm_f32};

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

const BLOCK_OPS_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry matmul_f32(
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_out_dim,
    .param .u32 param_in_dim
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_x];
    ld.param.u64 %rd2, [param_w];
    ld.param.u64 %rd3, [param_y];
    ld.param.u32 %r1, [param_rows];
    ld.param.u32 %r2, [param_out_dim];
    ld.param.u32 %r3, [param_in_dim];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.s32 %r7, %r4, %r5, %r6;
    mul.lo.s32 %r8, %r1, %r2;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra DONE;

    div.u32 %r9, %r7, %r2;   // row
    rem.u32 %r10, %r7, %r2;  // col (out_idx)

    mul.lo.s32 %r11, %r9, %r3;
    mul.lo.s32 %r12, %r10, %r3;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;

LOOP_K:
    setp.ge.u32 %p2, %r13, %r3;
    @%p2 bra END_K;

    add.s32 %r4, %r11, %r13;
    mul.wide.u32 %rd4, %r4, 4;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];

    add.s32 %r5, %r12, %r13;
    mul.wide.u32 %rd6, %r5, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];

    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.s32 %r13, %r13, 1;
    bra LOOP_K;

END_K:
    mul.wide.u32 %rd8, %r7, 4;
    add.s64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;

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

fn cuda_matmul_f32(
    x: &[f32],
    w: &[f32],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, String> {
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

        cu_init(0);
        let mut dev: CuDevice = 0;
        cu_device_get(&mut dev, 0);
        let mut ctx: CuContext = ptr::null_mut();
        cu_ctx_create(&mut ctx, 0, dev);

        let ptx_c = CString::new(BLOCK_OPS_PTX).unwrap();
        let mut module: CuModule = ptr::null_mut();
        let rc = cu_module_load_data(&mut module, ptx_c.as_ptr() as *const c_void);
        if rc != 0 {
            cu_ctx_destroy(ctx);
            return Err(format!("cuModuleLoadData failed: {rc}"));
        }

        let fn_name = CString::new("matmul_f32").unwrap();
        let mut func: CuFunction = ptr::null_mut();
        let rc = cu_module_get_fn(&mut func, module, fn_name.as_ptr());
        if rc != 0 {
            cu_module_unload(module);
            cu_ctx_destroy(ctx);
            return Err(format!("cuModuleGetFunction failed: {rc}"));
        }

        let x_bytes = std::mem::size_of_val(x);
        let w_bytes = std::mem::size_of_val(w);
        let y_bytes = rows * out_dim * std::mem::size_of::<f32>();

        let mut d_x: CuDevicePtr = 0;
        let mut d_w: CuDevicePtr = 0;
        let mut d_y: CuDevicePtr = 0;
        cu_mem_alloc(&mut d_x, x_bytes);
        cu_mem_alloc(&mut d_w, w_bytes);
        cu_mem_alloc(&mut d_y, y_bytes);

        cu_memcpy_htod(d_x, x.as_ptr() as *const c_void, x_bytes);
        cu_memcpy_htod(d_w, w.as_ptr() as *const c_void, w_bytes);

        let mut rows_u32 = rows as u32;
        let mut out_u32 = out_dim as u32;
        let mut in_u32 = in_dim as u32;
        let mut params: [*mut c_void; 6] = [
            (&mut d_x as *mut CuDevicePtr) as *mut c_void,
            (&mut d_w as *mut CuDevicePtr) as *mut c_void,
            (&mut d_y as *mut CuDevicePtr) as *mut c_void,
            (&mut rows_u32 as *mut u32) as *mut c_void,
            (&mut out_u32 as *mut u32) as *mut c_void,
            (&mut in_u32 as *mut u32) as *mut c_void,
        ];

        let total = (rows * out_dim) as u32;
        let block_x: u32 = 64;
        let grid_x: u32 = (total + block_x - 1) / block_x;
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

        let mut out = vec![0.0f32; rows * out_dim];
        cu_memcpy_dtoh(out.as_mut_ptr() as *mut c_void, d_y, y_bytes);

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

/// Weights for a Llama/Qwen2 Transformer block.
pub struct TransformerBlockWeights {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub eps: f32,
}

fn cpu_matmul_f32(x: &[f32], w: &[f32], rows: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        for c in 0..out_dim {
            let mut acc = 0.0f32;
            for k in 0..in_dim {
                acc += x[r * in_dim + k] * w[c * in_dim + k];
            }
            out[r * out_dim + c] = acc;
        }
    }
    out
}

fn causal_attention_f32(q: &[f32], k: &[f32], v: &[f32], seq_len: usize, dim: usize) -> Vec<f32> {
    let scale = 1.0f32 / (dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * dim];
    for i in 0..seq_len {
        let mut scores = vec![0.0f32; i + 1];
        let mut max_s = f32::NEG_INFINITY;
        for j in 0..=i {
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += q[i * dim + d] * k[j * dim + d];
            }
            let s = dot * scale;
            scores[j] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        for j in 0..=i {
            let p = scores[j] / sum_exp;
            for d in 0..dim {
                out[i * dim + d] += p * v[j * dim + d];
            }
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Golden CPU reference for a Llama/Qwen2 Transformer block.
pub fn cpu_transformer_block_f32(
    x: &[f32],
    seq_len: usize,
    w: &TransformerBlockWeights,
) -> Vec<f32> {
    let d = w.hidden_dim;
    let inter = w.intermediate_dim;

    let norm1 = cpu_rmsnorm_f32(x, &w.attn_norm, seq_len, d, w.eps);
    let q = cpu_matmul_f32(&norm1, &w.wq, seq_len, d, d);
    let k = cpu_matmul_f32(&norm1, &w.wk, seq_len, d, d);
    let v = cpu_matmul_f32(&norm1, &w.wv, seq_len, d, d);
    let attn = causal_attention_f32(&q, &k, &v, seq_len, d);
    let attn_out = cpu_matmul_f32(&attn, &w.wo, seq_len, d, d);

    let h: Vec<f32> = x.iter().zip(attn_out.iter()).map(|(a, b)| a + b).collect();
    let norm2 = cpu_rmsnorm_f32(&h, &w.ffn_norm, seq_len, d, w.eps);
    let gate = cpu_matmul_f32(&norm2, &w.w_gate, seq_len, inter, d);
    let up = cpu_matmul_f32(&norm2, &w.w_up, seq_len, inter, d);
    let swiglu: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect();
    let ffn_out = cpu_matmul_f32(&swiglu, &w.w_down, seq_len, d, inter);

    h.iter().zip(ffn_out.iter()).map(|(a, b)| a + b).collect()
}

/// Native CUDA Transformer block forward pass using GPU RMSNorm and MatMul PTX kernels.
pub fn cuda_transformer_block_f32(
    x: &[f32],
    seq_len: usize,
    w: &TransformerBlockWeights,
) -> Result<Vec<f32>, String> {
    let d = w.hidden_dim;
    let inter = w.intermediate_dim;

    let norm1 = cuda_rmsnorm_f32(x, &w.attn_norm, seq_len, d, w.eps)?;
    let q = cuda_matmul_f32(&norm1, &w.wq, seq_len, d, d)?;
    let k = cuda_matmul_f32(&norm1, &w.wk, seq_len, d, d)?;
    let v = cuda_matmul_f32(&norm1, &w.wv, seq_len, d, d)?;
    let attn = causal_attention_f32(&q, &k, &v, seq_len, d);
    let attn_out = cuda_matmul_f32(&attn, &w.wo, seq_len, d, d)?;

    let h: Vec<f32> = x.iter().zip(attn_out.iter()).map(|(a, b)| a + b).collect();
    let norm2 = cuda_rmsnorm_f32(&h, &w.ffn_norm, seq_len, d, w.eps)?;
    let gate = cuda_matmul_f32(&norm2, &w.w_gate, seq_len, inter, d)?;
    let up = cuda_matmul_f32(&norm2, &w.w_up, seq_len, inter, d)?;
    let swiglu: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect();
    let ffn_out = cuda_matmul_f32(&swiglu, &w.w_down, seq_len, d, inter)?;

    Ok(h.iter().zip(ffn_out.iter()).map(|(a, b)| a + b).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_transformer_block_matches_golden() {
        let seq_len = 4usize;
        let d = 16usize;
        let inter = 32usize;
        let mk = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * scale).collect()
        };

        let weights = TransformerBlockWeights {
            hidden_dim: d,
            intermediate_dim: inter,
            attn_norm: vec![1.0; d],
            wq: mk(d * d, 0.05),
            wk: mk(d * d, 0.05),
            wv: mk(d * d, 0.05),
            wo: mk(d * d, 0.05),
            ffn_norm: vec![1.0; d],
            w_gate: mk(inter * d, 0.05),
            w_up: mk(inter * d, 0.05),
            w_down: mk(d * inter, 0.05),
            eps: 1e-5,
        };
        let x = mk(seq_len * d, 0.1);

        let golden = cpu_transformer_block_f32(&x, seq_len, &weights);
        let gpu = cuda_transformer_block_f32(&x, seq_len, &weights)
            .expect("CUDA Transformer block should execute on GPU");

        assert_eq!(golden.len(), gpu.len());
        let max_diff = golden
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Transformer block GPU/golden max_diff={max_diff} exceeded 1e-4"
        );
    }
}
