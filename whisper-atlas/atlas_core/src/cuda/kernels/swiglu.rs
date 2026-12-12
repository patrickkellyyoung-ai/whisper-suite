//! Fused SiLU(gate) * up on the GPU. PTX is loaded through the CUDA driver.

use std::ffi::c_void;
use std::ptr;

const PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p<4>;
    .reg .b32 %r<6>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r2, [p_n];
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra DONE;

    ld.param.u64 %rd2, [p_gate];
    ld.param.u64 %rd3, [p_up];
    ld.param.u64 %rd4, [p_out];
    mul.wide.u32 %rd5, %r4, 4;
    add.s64 %rd6, %rd2, %rd5;
    add.s64 %rd7, %rd3, %rd5;
    add.s64 %rd8, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];

    neg.f32 %f3, %f1;
    mul.rn.f32 %f4, %f3, 0f3FB8AA3B;
    cvt.rni.f32.f32 %f4, %f4;
    mul.rn.f32 %f5, %f4, 0f3F317218;
    sub.rn.f32 %f5, %f3, %f5;
    mov.f32 %f6, 0f37D00D01;
    fma.rn.f32 %f6, %f6, %f5, 0f39500D01;
    fma.rn.f32 %f6, %f6, %f5, 0f3AB60B61;
    fma.rn.f32 %f6, %f6, %f5, 0f3C088889;
    fma.rn.f32 %f6, %f6, %f5, 0f3D2AAAAB;
    fma.rn.f32 %f6, %f6, %f5, 0f3E2AAAAB;
    fma.rn.f32 %f6, %f6, %f5, 0f3F000000;
    fma.rn.f32 %f6, %f6, %f5, 0f3F800000;
    fma.rn.f32 %f6, %f6, %f5, 0f3F800000;

    mov.f32 %f7, 0f3F800000;
SCALE_POS:
    setp.gt.f32 %p2, %f4, 0f00000000;
    @!%p2 bra SCALE_NEG;
    mul.rn.f32 %f7, %f7, 0f40000000;
    sub.rn.f32 %f4, %f4, 0f3F800000;
    bra SCALE_POS;
SCALE_NEG:
    setp.lt.f32 %p3, %f4, 0f00000000;
    @!%p3 bra APPLY;
    mul.rn.f32 %f7, %f7, 0f3F000000;
    add.rn.f32 %f4, %f4, 0f3F800000;
    bra SCALE_NEG;
APPLY:
    mul.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f6, %f6, 0f3F800000;
    div.rn.f32 %f6, 0f3F800000, %f6;
    mul.rn.f32 %f6, %f1, %f6;
    mul.rn.f32 %f6, %f6, %f2;
    st.global.f32 [%rd8], %f6;
DONE:
    ret;
}
"#;

type Fn0 = unsafe extern "C" fn(u32) -> i32;
type FnDev = unsafe extern "C" fn(*mut i32, i32) -> i32;
type FnCtx = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type FnCtxD = unsafe extern "C" fn(*mut c_void) -> i32;
type FnAlloc = unsafe extern "C" fn(*mut u64, usize) -> i32;
type FnFree = unsafe extern "C" fn(u64) -> i32;
type FnH2D = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
type FnD2H = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type FnMod = unsafe extern "C" fn(*mut *mut c_void, *const i8) -> i32;
type FnFun = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const i8) -> i32;
type FnUnload = unsafe extern "C" fn(*mut c_void) -> i32;
type FnLaunch = unsafe extern "C" fn(
    *mut c_void,
    u32, u32, u32,
    u32, u32, u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

struct Driver {
    init: Fn0,
    device_get: FnDev,
    ctx_create: FnCtx,
    ctx_destroy: FnCtxD,
    mem_alloc: FnAlloc,
    mem_free: FnFree,
    h2d: FnH2D,
    d2h: FnD2H,
    module_load: FnMod,
    get_fn: FnFun,
    module_unload: FnUnload,
    launch: FnLaunch,
}

fn proc<T>(module: *mut c_void, name: &[u8]) -> Result<T, String> {
    let symbol = unsafe { GetProcAddress(module, name.as_ptr() as *const i8) };
    if symbol.is_null() {
        return Err(format!("missing {}", String::from_utf8_lossy(name)));
    }
    Ok(unsafe { std::mem::transmute_copy(&symbol) })
}

fn load() -> Result<Driver, String> {
    let wide: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err("nvcuda.dll is not loaded".into());
    }
    Ok(Driver {
        init: proc(module, b"cuInit\0")?,
        device_get: proc(module, b"cuDeviceGet\0")?,
        ctx_create: proc(module, b"cuCtxCreate_v2\0")?,
        ctx_destroy: proc(module, b"cuCtxDestroy_v2\0")?,
        mem_alloc: proc(module, b"cuMemAlloc_v2\0")?,
        mem_free: proc(module, b"cuMemFree_v2\0")?,
        h2d: proc(module, b"cuMemcpyHtoD_v2\0")?,
        d2h: proc(module, b"cuMemcpyDtoH_v2\0")?,
        module_load: proc(module, b"cuModuleLoadData\0")?,
        get_fn: proc(module, b"cuModuleGetFunction\0")?,
        module_unload: proc(module, b"cuModuleUnload\0")?,
        launch: proc(module, b"cuLaunchKernel\0")?,
    })
}

fn ok(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed with CUDA code {code}"))
    }
}

pub fn cpu_swiglu(gate: f32, up: f32) -> f32 {
    let sigmoid = 1.0 / (1.0 + (-gate).exp());
    gate * sigmoid * up
}

/// Run fused `silu(gate) * up` on device 0. Lengths must match.
pub fn swiglu_gpu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    if gate.len() != up.len() {
        return Err("gate and up lengths differ".into());
    }
    if gate.is_empty() {
        return Ok(Vec::new());
    }
    let driver = load()?;
    let bytes = gate.len() * 4;
    unsafe {
        ok((driver.init)(0), "cuInit")?;
        let mut device = 0;
        ok((driver.device_get)(&mut device, 0), "cuDeviceGet")?;
        let mut ctx = ptr::null_mut();
        ok((driver.ctx_create)(&mut ctx, 0, device), "cuCtxCreate")?;
        let mut image = PTX.as_bytes().to_vec();
        image.push(0);
        let mut module = ptr::null_mut();
        let loaded = (driver.module_load)(&mut module, image.as_ptr() as *const i8);
        if loaded != 0 {
            (driver.ctx_destroy)(ctx);
            return Err(format!("cuModuleLoadData failed with CUDA code {loaded}"));
        }
        let mut function = ptr::null_mut();
        let named = (driver.get_fn)(&mut function, module, b"swiglu_f32\0".as_ptr() as *const i8);
        if named != 0 {
            (driver.module_unload)(module);
            (driver.ctx_destroy)(ctx);
            return Err(format!("cuModuleGetFunction failed with CUDA code {named}"));
        }
        let mut gate_ptr = 0u64;
        let mut up_ptr = 0u64;
        let mut out_ptr = 0u64;
        let allocs = [
            (driver.mem_alloc)(&mut gate_ptr, bytes),
            (driver.mem_alloc)(&mut up_ptr, bytes),
            (driver.mem_alloc)(&mut out_ptr, bytes),
        ];
        if allocs.iter().any(|c| *c != 0) {
            if gate_ptr != 0 { (driver.mem_free)(gate_ptr); }
            if up_ptr != 0 { (driver.mem_free)(up_ptr); }
            if out_ptr != 0 { (driver.mem_free)(out_ptr); }
            (driver.module_unload)(module);
            (driver.ctx_destroy)(ctx);
            return Err("cuMemAlloc failed".into());
        }
        let h2d_gate = (driver.h2d)(gate_ptr, gate.as_ptr() as *const c_void, bytes);
        let h2d_up = (driver.h2d)(up_ptr, up.as_ptr() as *const c_void, bytes);
        let mut n = gate.len() as u32;
        let mut params = [
            &mut gate_ptr as *mut u64 as *mut c_void,
            &mut up_ptr as *mut u64 as *mut c_void,
            &mut out_ptr as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        let blocks = (n + 255) / 256;
        let launched = (driver.launch)(
            function,
            blocks, 1, 1,
            256, 1, 1,
            0,
            ptr::null_mut(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        let mut out = vec![0f32; gate.len()];
        let copied = if launched == 0 {
            (driver.d2h)(out.as_mut_ptr() as *mut c_void, out_ptr, bytes)
        } else {
            launched
        };
        (driver.mem_free)(gate_ptr);
        (driver.mem_free)(up_ptr);
        (driver.mem_free)(out_ptr);
        (driver.module_unload)(module);
        (driver.ctx_destroy)(ctx);
        ok(h2d_gate, "H2D gate")?;
        ok(h2d_up, "H2D up")?;
        ok(launched, "cuLaunchKernel")?;
        ok(copied, "D2H")?;
        Ok(out)
    }
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_cpu_within_1e5() {
        let mut gate = Vec::new();
        let mut up = Vec::new();
        for i in 0..257 {
            let t = -6.0 + (12.0 * i as f32 / 256.0);
            gate.push(t);
            up.push((i as f32 * 0.017) - 1.3);
        }
        gate.extend_from_slice(&[0.0, 1.0, -1.0, 4.5]);
        up.extend_from_slice(&[3.0, -2.0, 0.5, 0.25]);
        let gpu = swiglu_gpu(&gate, &up).expect("gpu swiglu");
        let mut worst = 0.0f32;
        for i in 0..gate.len() {
            let cpu = cpu_swiglu(gate[i], up[i]);
            worst = worst.max((gpu[i] - cpu).abs());
        }
        assert!(worst < 1.0e-5, "max abs error {worst}");
        assert_eq!(gpu[257], 0.0);
    }
}
