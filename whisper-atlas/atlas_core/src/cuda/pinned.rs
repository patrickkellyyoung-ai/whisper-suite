//! ATLAS-188: reusable page-locked (pinned) host staging buffers.
//!
//! Weight streaming host->device is fastest from page-locked host
//! memory: the copy engine can DMA without page-fault staging. This
//! pool allocates a fixed set of pinned slots once via the CUDA driver
//! API (`cuMemHostAlloc` with PORTABLE|MAPPED so each slot also has a
//! device pointer), then stages data slot-by-slot:
//!
//! ```text
//! let mut pool = PinnedPool::new(0, 4, 1 << 20)?;
//! let staged = pool.stage(&weights)?;          // copy into pinned slot
//! let dev = pool.alloc_device(staged.len())?;
//! pool.copy_h2d(&staged, dev)?;                // async copy + sync
//! pool.free_device(dev);
//! drop(staged);                                // slot reusable instantly
//! ```
//!
//! Dropping a [`PinnedStaging`] returns its slot to the pool
//! immediately; the pool counters (`transfers_completed`, staged
//! totals, active/free slots) make leaks observable - after any
//! sequence of transfers, `active_staged` returns to 0 and every slot
//! is free for reuse. Driver symbols are resolved at runtime from
//! `nvcuda.dll` (same pattern as `transfer.rs`); construction fails
//! cleanly with an error string on machines without CUDA.

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const CU_STREAM_DEFAULT: u32 = 0;
/// CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_MAPPED
const CU_MEMHOSTALLOC_PORTABLE_MAPPED: u32 = 0x1 | 0x2;

type CuInit = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type CuCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type CuMemFree = unsafe extern "system" fn(u64) -> i32;
type CuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32;
type CuMemHostFree = unsafe extern "system" fn(*mut c_void) -> i32;
type CuMemHostGetDevicePointer = unsafe extern "system" fn(*mut u64, *mut c_void, u32) -> i32;
type CuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
type CuStreamDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuStreamSync = unsafe extern "system" fn(*mut c_void) -> i32;
type CuHtoD = unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32;
type CuDtoH = unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> i32;

struct Driver {
    _module: *mut c_void,
    init: CuInit,
    device_get: CuDeviceGet,
    ctx_create: CuCtxCreate,
    ctx_destroy: CuCtxDestroy,
    mem_alloc: CuMemAlloc,
    mem_free: CuMemFree,
    host_alloc: CuMemHostAlloc,
    host_free: CuMemHostFree,
    host_device_ptr: CuMemHostGetDevicePointer,
    stream_create: CuStreamCreate,
    stream_destroy: CuStreamDestroy,
    stream_sync: CuStreamSync,
    h2d: CuHtoD,
    d2h: CuDtoH,
}

// Function pointers + the immutable module handle are safe to share.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

#[cfg(windows)]
fn proc<T>(module: *mut c_void, name: &[u8]) -> Result<T, String> {
    use std::os::raw::c_char;
    let symbol = unsafe { GetProcAddress(module, name.as_ptr() as *const c_char) };
    if symbol.is_null() {
        return Err(format!("missing CUDA symbol {}", String::from_utf8_lossy(name)));
    }
    Ok(unsafe { std::mem::transmute_copy(&symbol) })
}

#[cfg(windows)]
fn load_driver() -> Result<Driver, String> {
    let wide: Vec<u16> = "nvcuda.dll\0".encode_utf16().collect();
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err("nvcuda.dll is not available (no CUDA driver)".into());
    }
    // cuMemHostGetDevicePointer gained a _v2 export in newer toolkits;
    // accept either spelling.
    let host_device_ptr: CuMemHostGetDevicePointer =
        match proc(module, b"cuMemHostGetDevicePointer_v2\0") {
            Ok(f) => f,
            Err(_) => proc(module, b"cuMemHostGetDevicePointer\0")?,
        };
    Ok(Driver {
        _module: module,
        init: proc(module, b"cuInit\0")?,
        device_get: proc(module, b"cuDeviceGet\0")?,
        ctx_create: proc(module, b"cuCtxCreate_v2\0")?,
        ctx_destroy: proc(module, b"cuCtxDestroy_v2\0")?,
        mem_alloc: proc(module, b"cuMemAlloc_v2\0")?,
        mem_free: proc(module, b"cuMemFree_v2\0")?,
        host_alloc: proc(module, b"cuMemHostAlloc\0")?,
        host_free: proc(module, b"cuMemFreeHost\0")?,
        host_device_ptr,
        stream_create: proc(module, b"cuStreamCreate\0")?,
        stream_destroy: proc(module, b"cuStreamDestroy\0")?,
        stream_sync: proc(module, b"cuStreamSynchronize\0")?,
        h2d: proc(module, b"cuMemcpyHtoDAsync_v2\0")?,
        d2h: proc(module, b"cuMemcpyDtoHAsync_v2\0")?,
    })
}

#[cfg(not(windows))]
fn load_driver() -> Result<Driver, String> {
    Err("pinned pool driver loader is Windows-only (nvcuda.dll)".into())
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
}

fn check(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed with CUDA code {code}"))
    }
}

struct Slot {
    host: *mut c_void,
    device: u64,
    capacity: usize,
    in_use: bool,
}

// Slots are only touched under the pool mutex (or via a Staged handle
// that owns exclusive access to its slot), so sharing is sound.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

struct Inner {
    driver: Driver,
    ctx: *mut c_void,
    stream: *mut c_void,
    slots: Mutex<Vec<Slot>>,
    slot_bytes: usize,
    staged_total: AtomicUsize,
    active_staged: AtomicUsize,
    transfers_completed: AtomicUsize,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            if let Ok(mut slots) = self.slots.lock() {
                for slot in slots.iter() {
                    if !slot.host.is_null() {
                        let _ = (self.driver.host_free)(slot.host);
                    }
                }
                slots.clear();
            }
            if !self.stream.is_null() {
                let _ = (self.driver.stream_destroy)(self.stream);
            }
            if !self.ctx.is_null() {
                let _ = (self.driver.ctx_destroy)(self.ctx);
            }
        }
    }
}

/// Handle to one staged pinned slot. Dropping it returns the slot to
/// the pool for immediate reuse.
pub struct PinnedStaging {
    inner: Arc<Inner>,
    slot: usize,
    len: usize,
}

impl PinnedStaging {
    pub fn slot_index(&self) -> usize {
        self.slot
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Device pointer for this slot's pinned allocation.
    pub fn device_ptr(&self) -> u64 {
        self.inner.slots.lock().unwrap()[self.slot].device
    }

    /// Host view of the staged bytes.
    pub fn host_slice(&self) -> &[u8] {
        let slots = self.inner.slots.lock().unwrap();
        let slot = &slots[self.slot];
        unsafe { std::slice::from_raw_parts(slot.host as *const u8, self.len) }
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        if let Ok(mut slots) = self.inner.slots.lock() {
            slots[self.slot].in_use = false;
        }
        self.inner.active_staged.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Pool of reusable pinned staging buffers for one CUDA device.
pub struct PinnedPool {
    inner: Arc<Inner>,
}

impl PinnedPool {
    /// Create a pool of `num_slots` pinned slots of `slot_bytes` each
    /// on device `device_ordinal` (context + stream created here).
    pub fn new(device_ordinal: i32, num_slots: usize, slot_bytes: usize) -> Result<Self, String> {
        if num_slots == 0 || slot_bytes == 0 {
            return Err("num_slots and slot_bytes must be positive".into());
        }
        let driver = load_driver()?;
        unsafe {
            check((driver.init)(0), "cuInit")?;
            let mut device = 0;
            check((driver.device_get)(&mut device, device_ordinal), "cuDeviceGet")?;
            let mut ctx = ptr::null_mut();
            check((driver.ctx_create)(&mut ctx, 0, device), "cuCtxCreate")?;
            let mut stream = ptr::null_mut();
            if (driver.stream_create)(&mut stream, CU_STREAM_DEFAULT) != 0 {
                let _ = (driver.ctx_destroy)(ctx);
                return Err("cuStreamCreate failed".into());
            }
            let mut slots: Vec<Slot> = Vec::new();
            let mut alloc_err: Option<String> = None;
            for _ in 0..num_slots {
                let mut host: *mut c_void = ptr::null_mut();
                let code = (driver.host_alloc)(&mut host, slot_bytes, CU_MEMHOSTALLOC_PORTABLE_MAPPED);
                if code != 0 || host.is_null() {
                    alloc_err = Some(format!("cuMemHostAlloc({slot_bytes}) failed with CUDA code {code}"));
                    break;
                }
                let mut dev: u64 = 0;
                let code = (driver.host_device_ptr)(&mut dev, host, 0);
                if code != 0 || dev == 0 {
                    let _ = (driver.host_free)(host);
                    alloc_err = Some(format!("cuMemHostGetDevicePointer failed with CUDA code {code}"));
                    break;
                }
                slots.push(Slot { host, device: dev, capacity: slot_bytes, in_use: false });
            }
            if let Some(err) = alloc_err {
                for slot in &slots {
                    let _ = (driver.host_free)(slot.host);
                }
                let _ = (driver.stream_destroy)(stream);
                let _ = (driver.ctx_destroy)(ctx);
                return Err(err);
            }
            Ok(PinnedPool {
                inner: Arc::new(Inner {
                    driver,
                    ctx,
                    stream,
                    slots: Mutex::new(slots),
                    slot_bytes,
                    staged_total: AtomicUsize::new(0),
                    active_staged: AtomicUsize::new(0),
                    transfers_completed: AtomicUsize::new(0),
                }),
            })
        }
    }

    pub fn num_slots(&self) -> usize {
        self.inner.slots.lock().unwrap().len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.inner.slot_bytes
    }

    /// Copy `data` into a free pinned slot (first-fit). The returned
    /// handle keeps the slot checked out until dropped.
    pub fn stage(&self, data: &[u8]) -> Result<PinnedStaging, String> {
        if data.len() > self.inner.slot_bytes {
            return Err(format!(
                "staged data {} bytes exceeds pinned slot capacity {}",
                data.len(), self.inner.slot_bytes));
        }
        let slot_idx = {
            let mut slots = self.inner.slots.lock().unwrap();
            match slots.iter().position(|s| !s.in_use && s.capacity >= data.len()) {
                Some(idx) => {
                    slots[idx].in_use = true;
                    let host = slots[idx].host as *mut u8;
                    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host, data.len()) };
                    idx
                }
                None => {
                    return Err(format!(
                        "no free pinned slot ({} slots all in use); queue the transfer",
                        slots.len()))
                }
            }
        };
        self.inner.staged_total.fetch_add(1, Ordering::AcqRel);
        self.inner.active_staged.fetch_add(1, Ordering::AcqRel);
        Ok(PinnedStaging { inner: Arc::clone(&self.inner), slot: slot_idx, len: data.len() })
    }

    /// Allocate raw device memory (caller frees with `free_device`).
    pub fn alloc_device(&self, bytes: usize) -> Result<u64, String> {
        let mut dev = 0u64;
        let code = unsafe { (self.inner.driver.mem_alloc)(&mut dev, bytes) };
        check(code, "cuMemAlloc")?;
        Ok(dev)
    }

    pub fn free_device(&self, dev: u64) {
        if dev != 0 {
            let _ = unsafe { (self.inner.driver.mem_free)(dev) };
        }
    }

    /// Async-copy staged pinned bytes to `dst_device`, then synchronize.
    pub fn copy_h2d(&self, staged: &PinnedStaging, dst_device: u64) -> Result<(), String> {
        let slots = self.inner.slots.lock().unwrap();
        let slot = &slots[staged.slot];
        let code = unsafe {
            (self.inner.driver.h2d)(dst_device, slot.host, staged.len, self.inner.stream)
        };
        drop(slots);
        check(code, "cuMemcpyHtoDAsync")?;
        check(unsafe { (self.inner.driver.stream_sync)(self.inner.stream) }, "cuStreamSynchronize")?;
        self.inner.transfers_completed.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Async-copy device bytes back into a pageable host buffer + sync.
    pub fn copy_d2h(&self, dst_host: &mut [u8], src_device: u64) -> Result<(), String> {
        let code = unsafe {
            (self.inner.driver.d2h)(dst_host.as_mut_ptr() as *mut c_void, src_device,
                                    dst_host.len(), self.inner.stream)
        };
        check(code, "cuMemcpyDtoHAsync")?;
        check(unsafe { (self.inner.driver.stream_sync)(self.inner.stream) }, "cuStreamSynchronize")?;
        Ok(())
    }

    /// (free_slots, active_staged, staged_total, transfers_completed)
    pub fn stats(&self) -> (usize, usize, usize, usize) {
        let slots = self.inner.slots.lock().unwrap();
        let free = slots.iter().filter(|s| !s.in_use).count();
        (
            free,
            self.inner.active_staged.load(Ordering::Acquire),
            self.inner.staged_total.load(Ordering::Acquire),
            self.inner.transfers_completed.load(Ordering::Acquire),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(seed: u32, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in 0..(len / 4) {
            v.extend_from_slice(&(seed.wrapping_add(i as u32)).to_le_bytes());
        }
        v.truncate(len);
        v
    }

    #[test]
    fn hundred_transfers_with_zero_leaks() {
        let pool = match PinnedPool::new(0, 4, 8192) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("skipping pinned pool test (no CUDA): {e}");
                return;
            }
        };
        assert_eq!(pool.stats(), (4, 0, 0, 0));
        for iter in 0..100u32 {
            let data = pattern(iter * 7919, 4096);
            let staged = pool.stage(&data).unwrap();
            assert_eq!(staged.host_slice(), data.as_slice());
            let dev = pool.alloc_device(data.len()).unwrap();
            pool.copy_h2d(&staged, dev).unwrap();
            let mut back = vec![0u8; data.len()];
            pool.copy_d2h(&mut back, dev).unwrap();
            pool.free_device(dev);
            assert_eq!(back, data, "transfer {iter} corrupted");
            drop(staged);
            assert_eq!(pool.stats().1, 0, "staged slot leaked at iteration {iter}");
        }
        let (free, active, staged_total, transfers) = pool.stats();
        assert_eq!((free, active), (4, 0), "all slots returned after 100 transfers");
        assert_eq!(staged_total, 100);
        assert_eq!(transfers, 100);
    }

    #[test]
    fn pool_exhaustion_and_immediate_reuse() {
        let pool = match PinnedPool::new(0, 2, 1024) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("skipping pinned pool test (no CUDA): {e}");
                return;
            }
        };
        let a = pool.stage(&pattern(1, 512)).unwrap();
        let b = pool.stage(&pattern(2, 512)).unwrap();
        assert!(pool.stage(&pattern(3, 16)).is_err(), "exhausted pool must refuse");
        let freed_slot = a.slot_index();
        drop(a);
        let c = pool.stage(&pattern(3, 16)).unwrap();
        assert_eq!(c.slot_index(), freed_slot, "freed slot immediately reusable");
        assert_eq!(c.host_slice(), pattern(3, 16).as_slice());
        drop(b);
        drop(c);
        assert_eq!(pool.stats(), (2, 0, 3, 0));
    }

    #[test]
    fn oversize_stage_is_rejected() {
        let pool = match PinnedPool::new(0, 1, 64) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("skipping pinned pool test (no CUDA): {e}");
                return;
            }
        };
        assert!(pool.stage(&vec![0u8; 65]).is_err());
        let ok = pool.stage(&vec![7u8; 64]).unwrap();
        assert_eq!(ok.host_slice(), vec![7u8; 64].as_slice());
    }
}
