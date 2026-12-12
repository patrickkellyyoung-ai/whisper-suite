//! ATLAS-113: 64-byte aligned buffer pool with live byte accounting.
//!
//! [`BufferPool::alloc`] hands out [`AlignedBuffer`]s whose storage is
//! 64-byte aligned (cache-line alignment, safe for SIMD kernels). Dropped
//! buffers return their storage to the pool's free list for reuse; the
//! pool tracks live allocated bytes and buffer counts atomically, so
//! `live_bytes()` returns to exactly 0 once every buffer is dropped.
//!
//! Buffers hold an `Arc` back-reference to the pool state, so a buffer
//! outliving its pool stays valid (and still accounts correctly) until it
//! is itself dropped. Zero-length allocations are valid aligned buffers.

use std::alloc::Layout;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Alignment guaranteed for every pooled buffer, in bytes.
pub const BUFFER_ALIGNMENT: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllocError {
    /// Layout computation failed (size too large for alignment rules).
    InvalidLayout { size: usize },
    /// The system allocator returned null.
    OutOfMemory { requested: usize },
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AllocError::InvalidLayout { size } => {
                write!(f, "invalid allocation layout for {size} bytes at {BUFFER_ALIGNMENT}-byte alignment")
            }
            AllocError::OutOfMemory { requested } => {
                write!(f, "allocation of {requested} bytes failed")
            }
        }
    }
}

impl std::error::Error for AllocError {}

pub type Result<T> = std::result::Result<T, AllocError>;

struct Slot {
    ptr: NonNull<u8>,
    capacity: usize,
    layout: Layout,
}

// Sized storage is only touched through AlignedBuffer's exclusive &self
// access, so moving/sharing the slot between threads is sound.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

struct PoolState {
    idle: Mutex<Vec<Slot>>,
    live_bytes: AtomicUsize,
    live_buffers: AtomicUsize,
    total_allocated: AtomicUsize, // cumulative requested bytes, never decreases
    high_water: AtomicUsize,
}

impl PoolState {
    fn new() -> Self {
        PoolState {
            idle: Mutex::new(Vec::new()),
            live_bytes: AtomicUsize::new(0),
            live_buffers: AtomicUsize::new(0),
            total_allocated: AtomicUsize::new(0),
            high_water: AtomicUsize::new(0),
        }
    }

    fn take(&self, len: usize) -> Result<(NonNull<u8>, usize, Layout)> {
        let mut idle = self.idle.lock().expect("pool free-list mutex poisoned");
        if let Some(pos) = idle.iter().position(|s| s.capacity >= len) {
            let slot = idle.swap_remove(pos);
            return Ok((slot.ptr, slot.capacity, slot.layout));
        }
        drop(idle);
        let capacity = len.max(1);
        let layout = Layout::from_size_align(capacity, BUFFER_ALIGNMENT)
            .map_err(|_| AllocError::InvalidLayout { size: len })?;
        let ptr = NonNull::new(unsafe { std::alloc::alloc(layout) })
            .ok_or(AllocError::OutOfMemory { requested: len })?;
        Ok((ptr, capacity, layout))
    }

    fn release(&self, ptr: NonNull<u8>, capacity: usize, layout: Layout) {
        let mut idle = self.idle.lock().expect("pool free-list mutex poisoned");
        idle.push(Slot { ptr, capacity, layout });
    }
}

impl Drop for PoolState {
    fn drop(&mut self) {
        if let Ok(mut idle) = self.idle.lock() {
            for slot in idle.drain(..) {
                unsafe { std::alloc::dealloc(slot.ptr.as_ptr(), slot.layout) };
            }
        }
    }
}

/// A 64-byte aligned byte buffer owned by a [`BufferPool`]. Dereferences
/// to `[u8]` of the requested length. Dropping returns the storage to
/// the pool and decrements the live byte accounting.
pub struct AlignedBuffer {
    state: Arc<PoolState>,
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Requested length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw pointer (64-byte aligned). Valid while `self` is alive.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// View the buffer as f32 values (requires len % 4 == 0 and alignment,
    /// which the pool guarantees). Panics on a non-multiple-of-4 length -
    /// use [`AlignedBuffer::as_bytes`] for arbitrary views.
    pub fn as_f32_slice(&self) -> Vec<f32> {
        assert_eq!(self.len % 4, 0, "f32 view needs a multiple-of-4 length");
        self.as_ref()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

impl AsRef<[u8]> for AlignedBuffer {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: ptr is valid for `capacity` >= len bytes while self lives.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl AsMut<[u8]> for AlignedBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above; &mut self guarantees exclusivity.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Deref for AlignedBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_ref()
    }
}

impl DerefMut for AlignedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        self.state.live_bytes.fetch_sub(self.len, Ordering::AcqRel);
        self.state.live_buffers.fetch_sub(1, Ordering::AcqRel);
        self.state.release(self.ptr, self.capacity, self.layout);
    }
}

/// Pool of 64-byte aligned buffers with reuse and live accounting.
pub struct BufferPool {
    state: Arc<PoolState>,
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferPool")
            .field("live_bytes", &self.live_bytes())
            .field("live_buffers", &self.live_buffers())
            .finish()
    }
}

impl BufferPool {
    pub fn new() -> Self {
        BufferPool { state: Arc::new(PoolState::new()) }
    }

    /// Allocate a zero-initialized-length buffer of `len` bytes (storage
    /// is 64-byte aligned; contents are unspecified until written).
    pub fn alloc(&self, len: usize) -> Result<AlignedBuffer> {
        let (ptr, capacity, layout) = self.state.take(len)?;
        let live = self.state.live_bytes.fetch_add(len, Ordering::AcqRel) + len;
        self.state.live_buffers.fetch_add(1, Ordering::AcqRel);
        self.state.total_allocated.fetch_add(len, Ordering::AcqRel);
        self.state.high_water.fetch_max(live, Ordering::AcqRel);
        Ok(AlignedBuffer { state: Arc::clone(&self.state), ptr, len, capacity, layout })
    }

    /// Live requested bytes across all outstanding buffers.
    pub fn live_bytes(&self) -> usize {
        self.state.live_bytes.load(Ordering::Acquire)
    }

    /// Number of outstanding buffers.
    pub fn live_buffers(&self) -> usize {
        self.state.live_buffers.load(Ordering::Acquire)
    }

    /// Cumulative requested bytes ever allocated from this pool.
    pub fn total_allocated(&self) -> usize {
        self.state.total_allocated.load(Ordering::Acquire)
    }

    /// Peak live bytes observed.
    pub fn high_water_bytes(&self) -> usize {
        self.state.high_water.load(Ordering::Acquire)
    }

    /// Buffers currently sitting in the free list (retained storage).
    pub fn idle_buffers(&self) -> usize {
        self.state.idle.lock().expect("pool free-list mutex poisoned").len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_size_is_64_byte_aligned() {
        let pool = BufferPool::new();
        for len in [0usize, 1, 3, 63, 64, 65, 100, 4096] {
            let buf = pool.alloc(len).unwrap();
            assert_eq!(buf.len(), len);
            assert_eq!(buf.as_ptr() as usize % BUFFER_ALIGNMENT, 0,
                       "len {len} ptr {:p} not 64-aligned", buf.as_ptr());
            assert_eq!(buf.as_ref().len(), len);
        }
        assert_eq!(pool.live_bytes(), 0, "all dropped at loop end");
        assert_eq!(pool.live_buffers(), 0);
    }

    #[test]
    fn live_bytes_return_to_zero_after_drop() {
        let pool = BufferPool::new();
        assert_eq!(pool.live_bytes(), 0);
        {
            let a = pool.alloc(100).unwrap();
            let _b = pool.alloc(28).unwrap();
            assert_eq!(pool.live_bytes(), 128);
            assert_eq!(pool.live_buffers(), 2);
            assert_eq!(pool.high_water_bytes(), 128);
            drop(a);
            assert_eq!(pool.live_bytes(), 28);
            assert_eq!(pool.live_buffers(), 1);
        }
        assert_eq!(pool.live_bytes(), 0, "acceptance: allocated bytes return to 0 after drop");
        assert_eq!(pool.live_buffers(), 0);
        assert_eq!(pool.total_allocated(), 128);
        assert_eq!(pool.idle_buffers(), 2, "both storages retained for reuse");
    }

    #[test]
    fn dropped_storage_is_reused() {
        let pool = BufferPool::new();
        let ptr1 = {
            let buf = pool.alloc(128).unwrap();
            buf.as_ptr()
        };
        assert_eq!(pool.idle_buffers(), 1);
        let buf = pool.alloc(64).unwrap();
        assert_eq!(buf.as_ptr(), ptr1, "same-sized-or-larger request reuses the freed slot");
        assert_eq!(pool.live_bytes(), 64, "accounting tracks the new request, not the slot");
        assert_eq!(pool.idle_buffers(), 0);
    }

    #[test]
    fn buffer_outlives_pool_and_stays_usable() {
        let buf = {
            let pool = BufferPool::new();
            let mut b = pool.alloc(16).unwrap();
            b[0] = 42;
            b[15] = 7;
            b
        }; // pool dropped here; Arc state keeps accounting/storage alive
        assert_eq!(buf[0], 42);
        assert_eq!(buf[15], 7);
        // Write/read through the mutable view after pool death.
        let mut buf = buf;
        buf[1] = 9;
        assert_eq!(buf[1], 9);
        drop(buf); // must not panic or double-free
    }

    #[test]
    fn contents_round_trip_and_f32_view() {
        let pool = BufferPool::new();
        let mut buf = pool.alloc(16).unwrap();
        for (i, v) in [1.5f32, -2.25, 0.0, 42.0].iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(buf.as_f32_slice(), vec![1.5, -2.25, 0.0, 42.0]);
        assert_eq!(pool.live_bytes(), 16);
        drop(buf);
        assert_eq!(pool.live_bytes(), 0);
    }
}
