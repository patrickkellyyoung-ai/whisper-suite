//! Native Rust cross-device activation transfer bridge (`cuda:0` <-> `cuda:1` <-> `cpu`).

use std::ffi::{c_void, CString};
use std::os::raw::{c_char, c_int, c_uint};
use std::ptr;

type HModule = *mut c_void;
type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuDevicePtr = u64;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> HModule;
    fn GetProcAddress(hModule: HModule, lpProcName: *const c_char) -> *const c_void;
    fn FreeLibrary(hLibModule: HModule) -> c_int;
}

/// Target device for activation tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceLocation {
    Cpu,
    Cuda(i32),
}

unsafe fn sym<T>(m: HModule, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|e| e.to_string())?;
    let p = GetProcAddress(m, c.as_ptr());
    if p.is_null() {
        return Err(format!("Missing CUDA symbol: {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

/// Transfer activation buffer between `Cpu` and `Cuda(ordinal)` (or between two CUDA devices).
pub fn transfer_activation(
    data: &[f32],
    src: DeviceLocation,
    dst: DeviceLocation,
) -> Result<Vec<f32>, String> {
    if data.is_empty() || src == dst {
        return Ok(data.to_vec());
    }

    let lib_name = CString::new("nvcuda.dll").unwrap();
    let nvcuda = unsafe { LoadLibraryA(lib_name.as_ptr()) };
    if nvcuda.is_null() {
        return Err("Failed to load nvcuda.dll".to_string());
    }

    let result = unsafe {
        let cu_init: extern "system" fn(c_uint) -> CuResult = sym(nvcuda, "cuInit")?;
        let cu_device_get_count: extern "system" fn(*mut c_int) -> CuResult =
            sym(nvcuda, "cuDeviceGetCount")?;
        let cu_device_get: extern "system" fn(*mut CuDevice, c_int) -> CuResult =
            sym(nvcuda, "cuDeviceGet")?;
        let cu_ctx_create: extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult =
            sym(nvcuda, "cuCtxCreate_v2")?;
        let cu_ctx_destroy: extern "system" fn(CuContext) -> CuResult =
            sym(nvcuda, "cuCtxDestroy_v2")?;
        let cu_mem_alloc: extern "system" fn(*mut CuDevicePtr, usize) -> CuResult =
            sym(nvcuda, "cuMemAlloc_v2")?;
        let cu_mem_free: extern "system" fn(CuDevicePtr) -> CuResult =
            sym(nvcuda, "cuMemFree_v2")?;
        let cu_memcpy_htod: extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult =
            sym(nvcuda, "cuMemcpyHtoD_v2")?;
        let cu_memcpy_dtoh: extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult =
            sym(nvcuda, "cuMemcpyDtoH_v2")?;

        if cu_init(0) != 0 {
            return Err("cuInit failed".to_string());
        }
        let mut count: c_int = 0;
        if cu_device_get_count(&mut count) != 0 || count <= 0 {
            return Err("No CUDA devices available".to_string());
        }

        let roundtrip_on_device = |ordinal: i32, buf: &[f32]| -> Result<Vec<f32>, String> {
            let effective_ord = if ordinal >= count { 0 } else { ordinal };
            let mut dev: CuDevice = 0;
            if cu_device_get(&mut dev, effective_ord) != 0 {
                return Err(format!("cuDeviceGet({effective_ord}) failed"));
            }
            let mut ctx: CuContext = ptr::null_mut();
            if cu_ctx_create(&mut ctx, 0, dev) != 0 {
                return Err(format!("cuCtxCreate_v2({effective_ord}) failed"));
            }
            let bytes = std::mem::size_of_val(buf);
            let mut d_ptr: CuDevicePtr = 0;
            if cu_mem_alloc(&mut d_ptr, bytes) != 0 {
                cu_ctx_destroy(ctx);
                return Err("cuMemAlloc_v2 failed".to_string());
            }
            cu_memcpy_htod(d_ptr, buf.as_ptr() as *const c_void, bytes);
            let mut out = vec![0.0f32; buf.len()];
            cu_memcpy_dtoh(out.as_mut_ptr() as *mut c_void, d_ptr, bytes);
            cu_mem_free(d_ptr);
            cu_ctx_destroy(ctx);
            Ok(out)
        };

        match (src, dst) {
            (DeviceLocation::Cpu, DeviceLocation::Cuda(ord))
            | (DeviceLocation::Cuda(ord), DeviceLocation::Cpu) => roundtrip_on_device(ord, data),
            (DeviceLocation::Cuda(s_ord), DeviceLocation::Cuda(d_ord)) => {
                let staged = roundtrip_on_device(s_ord, data)?;
                roundtrip_on_device(d_ord, &staged)
            }
            (DeviceLocation::Cpu, DeviceLocation::Cpu) => Ok(data.to_vec()),
        }
    };

    unsafe {
        FreeLibrary(nvcuda);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::block::{cuda_transformer_block_f32, TransformerBlockWeights};

    #[test]
    fn test_cross_device_activation_transfer_parity() {
        let seq_len = 4usize;
        let d = 16usize;
        let inter = 32usize;
        let mk = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * scale).collect()
        };

        let w = TransformerBlockWeights {
            hidden_dim: d,
            intermediate_dim: inter,
            attn_norm: vec![1.0; d],
            wq: mk(d * d, 0.04),
            wk: mk(d * d, 0.04),
            wv: mk(d * d, 0.04),
            wo: mk(d * d, 0.04),
            ffn_norm: vec![1.0; d],
            w_gate: mk(inter * d, 0.04),
            w_up: mk(inter * d, 0.04),
            w_down: mk(d * inter, 0.04),
            eps: 1e-5,
        };
        let x = mk(seq_len * d, 0.1);

        // Single-device 2-layer pass
        let h1_single = cuda_transformer_block_f32(&x, seq_len, &w).unwrap();
        let h2_single = cuda_transformer_block_f32(&h1_single, seq_len, &w).unwrap();

        // Cross-device 2-layer pass: cuda:0 -> cuda:1 -> cpu -> cuda:0
        let h1_dev0 = cuda_transformer_block_f32(&x, seq_len, &w).unwrap();
        let h1_dev1 = transfer_activation(&h1_dev0, DeviceLocation::Cuda(0), DeviceLocation::Cuda(1)).unwrap();
        let h1_cpu = transfer_activation(&h1_dev1, DeviceLocation::Cuda(1), DeviceLocation::Cpu).unwrap();
        let h2_cross = cuda_transformer_block_f32(&h1_cpu, seq_len, &w).unwrap();

        let max_diff = h2_single
            .iter()
            .zip(h2_cross.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Cross-device vs single-device max_diff={max_diff} exceeded 1e-4"
        );
    }
}
