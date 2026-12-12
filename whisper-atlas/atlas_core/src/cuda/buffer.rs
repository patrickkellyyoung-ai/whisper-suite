//! CUDA device buffer allocator & exact live VRAM ledger.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Errors returned by the CUDA device buffer allocator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaBufferError {
    ZeroSizeAllocation,
    OutOfMemory { requested: usize, available: usize },
}

impl fmt::Display for CudaBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSizeAllocation => write!(f, "cannot allocate 0-byte CUDA buffer"),
            Self::OutOfMemory { requested, available } => write!(
                f,
                "CUDA out of memory: requested {requested} bytes, available {available} bytes"
            ),
        }
    }
}

impl std::error::Error for CudaBufferError {}

#[derive(Debug)]
struct LedgerInner {
    device_id: usize,
    capacity_bytes: usize,
    allocated_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

/// Thread-safe VRAM ledger tracking live and peak device memory allocations.
#[derive(Debug, Clone)]
pub struct VramLedger {
    inner: Arc<LedgerInner>,
}

impl VramLedger {
    pub fn new(device_id: usize, capacity_bytes: usize) -> Self {
        Self {
            inner: Arc::new(LedgerInner {
                device_id,
                capacity_bytes,
                allocated_bytes: AtomicUsize::new(0),
                peak_bytes: AtomicUsize::new(0),
            }),
        }
    }

    pub fn device_id(&self) -> usize {
        self.inner.device_id
    }

    pub fn capacity_bytes(&self) -> usize {
        self.inner.capacity_bytes
    }

    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes.load(Ordering::SeqCst)
    }

    pub fn peak_bytes(&self) -> usize {
        self.inner.peak_bytes.load(Ordering::SeqCst)
    }

    pub fn available_bytes(&self) -> usize {
        self.inner
            .capacity_bytes
            .saturating_sub(self.allocated_bytes())
    }

    fn try_reserve(&self, bytes: usize) -> Result<(), CudaBufferError> {
        if bytes == 0 {
            return Err(CudaBufferError::ZeroSizeAllocation);
        }
        loop {
            let cur = self.inner.allocated_bytes.load(Ordering::SeqCst);
            let avail = self.inner.capacity_bytes.saturating_sub(cur);
            if bytes > avail {
                return Err(CudaBufferError::OutOfMemory {
                    requested: bytes,
                    available: avail,
                });
            }
            let next = cur + bytes;
            if self
                .inner
                .allocated_bytes
                .compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                self.inner.peak_bytes.fetch_max(next, Ordering::SeqCst);
                return Ok(());
            }
        }
    }

    fn release(&self, bytes: usize) {
        self.inner.allocated_bytes.fetch_sub(bytes, Ordering::SeqCst);
    }
}

/// Owned device buffer that automatically releases its VRAM on `Drop`.
#[derive(Debug)]
pub struct CudaBuffer {
    ledger: VramLedger,
    data: Vec<u8>,
}

impl CudaBuffer {
    pub fn allocate(ledger: &VramLedger, size_bytes: usize) -> Result<Self, CudaBufferError> {
        ledger.try_reserve(size_bytes)?;
        Ok(Self {
            ledger: ledger.clone(),
            data: vec![0u8; size_bytes],
        })
    }

    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn device_id(&self) -> usize {
        self.ledger.device_id()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        self.ledger.release(self.data.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocated_vram_returns_to_zero_on_drop() {
        let ledger = VramLedger::new(0, 4096);
        assert_eq!(ledger.allocated_bytes(), 0);

        {
            let b1 = CudaBuffer::allocate(&ledger, 1024).unwrap();
            assert_eq!(ledger.allocated_bytes(), 1024);
            let b2 = CudaBuffer::allocate(&ledger, 2048).unwrap();
            assert_eq!(ledger.allocated_bytes(), 3072);
            assert_eq!(ledger.peak_bytes(), 3072);
            drop(b1);
            assert_eq!(ledger.allocated_bytes(), 2048);
            drop(b2);
        }

        assert_eq!(ledger.allocated_bytes(), 0);
        assert_eq!(ledger.peak_bytes(), 3072);
    }

    #[test]
    fn maps_oom_error_cleanly() {
        let ledger = VramLedger::new(0, 1024);
        let _b = CudaBuffer::allocate(&ledger, 768).unwrap();
        let err = CudaBuffer::allocate(&ledger, 512).unwrap_err();
        assert_eq!(
            err,
            CudaBufferError::OutOfMemory {
                requested: 512,
                available: 256
            }
        );
    }
}
