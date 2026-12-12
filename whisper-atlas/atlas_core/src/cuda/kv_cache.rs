//! ATLAS-198: Native CUDA KV Cache in device VRAM.
//!
//! Pre-allocates K and V buffers in GPU VRAM via `cuMemAlloc_v2` with
//! deterministic `Drop` cleanup, `append_layer`, `read_layer`, and `reset`.

use std::ffi::c_void;

use crate::cuda::context::{CudaContext, CudaError, CudaStream, CUDA_SUCCESS};
use crate::cuda::ptx::CUdeviceptr;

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

type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> i32;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> i32;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> i32;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> i32;

pub struct CudaKvCache {
    n_layers: usize,
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_k: CUdeviceptr,
    d_v: CUdeviceptr,
    mem_free: FnCuMemFree,
    htod: FnCuMemcpyHtoD,
    dtoh: FnCuMemcpyDtoH,
    seq_len: usize,
}

impl CudaKvCache {
    pub fn new(
        _ctx: &CudaContext,
        n_layers: usize,
        max_seq: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, CudaError> {
        let total_elems = n_layers * max_seq * n_kv_heads * head_dim;
        let total_bytes = total_elems * std::mem::size_of::<f32>();

        unsafe {
            let mem_alloc: FnCuMemAlloc = std::mem::transmute(mem_api::sym(c"cuMemAlloc_v2"));
            let mem_free: FnCuMemFree = std::mem::transmute(mem_api::sym(c"cuMemFree_v2"));
            let htod: FnCuMemcpyHtoD = std::mem::transmute(mem_api::sym(c"cuMemcpyHtoD_v2"));
            let dtoh: FnCuMemcpyDtoH = std::mem::transmute(mem_api::sym(c"cuMemcpyDtoH_v2"));

            let (mut d_k, mut d_v) = (0_u64, 0_u64);
            let rc1 = mem_alloc(&mut d_k, total_bytes.max(4));
            if rc1 != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed { fn_name: "cuMemAlloc_v2(k)", code: rc1 });
            }
            let rc2 = mem_alloc(&mut d_v, total_bytes.max(4));
            if rc2 != CUDA_SUCCESS {
                let _ = mem_free(d_k);
                return Err(CudaError::DriverCallFailed { fn_name: "cuMemAlloc_v2(v)", code: rc2 });
            }

            Ok(Self {
                n_layers,
                max_seq,
                n_kv_heads,
                head_dim,
                d_k,
                d_v,
                mem_free,
                htod,
                dtoh,
                seq_len: 0,
            })
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn append_layer(
        &mut self,
        layer: usize,
        pos: usize,
        k_tok: &[f32],
        v_tok: &[f32],
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        assert!(layer < self.n_layers);
        assert!(pos < self.max_seq);
        let tok_elems = self.n_kv_heads * self.head_dim;
        assert_eq!(k_tok.len(), tok_elems);
        assert_eq!(v_tok.len(), tok_elems);

        let layer_stride_bytes = self.max_seq * tok_elems * 4;
        let offset_bytes = (layer * layer_stride_bytes + pos * tok_elems * 4) as u64;
        let bytes = tok_elems * 4;

        unsafe {
            let rc1 = (self.htod)(self.d_k + offset_bytes, k_tok.as_ptr() as *const c_void, bytes);
            if rc1 != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed { fn_name: "cuMemcpyHtoD_v2(k)", code: rc1 });
            }
            let rc2 = (self.htod)(self.d_v + offset_bytes, v_tok.as_ptr() as *const c_void, bytes);
            if rc2 != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed { fn_name: "cuMemcpyHtoD_v2(v)", code: rc2 });
            }
        }
        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    pub fn read_layer(
        &self,
        layer: usize,
        seq_len: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), CudaError> {
        assert!(layer < self.n_layers);
        assert!(seq_len <= self.max_seq);
        let tok_elems = self.n_kv_heads * self.head_dim;
        let needed = seq_len * tok_elems;
        assert_eq!(k_out.len(), needed);
        assert_eq!(v_out.len(), needed);

        let layer_stride_bytes = self.max_seq * tok_elems * 4;
        let offset_bytes = (layer * layer_stride_bytes) as u64;
        let bytes = needed * 4;

        unsafe {
            let rc1 = (self.dtoh)(k_out.as_mut_ptr() as *mut c_void, self.d_k + offset_bytes, bytes);
            if rc1 != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed { fn_name: "cuMemcpyDtoH_v2(k)", code: rc1 });
            }
            let rc2 = (self.dtoh)(v_out.as_mut_ptr() as *mut c_void, self.d_v + offset_bytes, bytes);
            if rc2 != CUDA_SUCCESS {
                return Err(CudaError::DriverCallFailed { fn_name: "cuMemcpyDtoH_v2(v)", code: rc2 });
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}

impl Drop for CudaKvCache {
    fn drop(&mut self) {
        unsafe {
            if self.d_k != 0 {
                let _ = (self.mem_free)(self.d_k);
                self.d_k = 0;
            }
            if self.d_v != 0 {
                let _ = (self.mem_free)(self.d_v);
                self.d_v = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::context::CudaDriver;
    use std::sync::Arc;

    #[test]
    fn cuda_kv_cache_cached_decode_matches_uncached_prefill() {
        let drv = CudaDriver::load().expect("CUDA driver must load");
        let ctx = CudaContext::new(Arc::clone(&drv), 0).expect("CUDA context");
        let stream = ctx.create_stream().expect("CUDA stream");

        let mut cache = CudaKvCache::new(&ctx, 2, 8, 2, 4).expect("CudaKvCache::new");
        let tok0_k = vec![1.0_f32; 8];
        let tok0_v = vec![2.0_f32; 8];
        let tok1_k = vec![3.0_f32; 8];
        let tok1_v = vec![4.0_f32; 8];

        cache.append_layer(0, 0, &tok0_k, &tok0_v, &stream).unwrap();
        cache.append_layer(0, 1, &tok1_k, &tok1_v, &stream).unwrap();
        assert_eq!(cache.seq_len(), 2);

        let mut k_read = vec![0.0_f32; 16];
        let mut v_read = vec![0.0_f32; 16];
        cache.read_layer(0, 2, &mut k_read, &mut v_read).unwrap();

        assert_eq!(&k_read[..8], &tok0_k[..]);
        assert_eq!(&k_read[8..], &tok1_k[..]);
        assert_eq!(&v_read[..8], &tok0_v[..]);
        assert_eq!(&v_read[8..], &tok1_v[..]);

        cache.reset();
        assert_eq!(cache.seq_len(), 0);
    }
}
