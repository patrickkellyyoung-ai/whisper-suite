//! ATLAS-412: lock-safe paged KV block table and prefix hash map.
//!
//! The pool hands out fixed-size KV blocks by id and tracks a reference count
//! per block so a block can back several sessions / prefix entries at once.
//!
//! Lock discipline (deadlock-free by construction):
//! - `PagedBlockPool` keeps *all* mutable state behind one `Mutex`, so
//!   allocation, sharing and release can never interleave partially.
//! - `PrefixCache` owns one `Mutex` for the hash map and only ever takes the
//!   pool lock *while already holding* its own lock (cache -> pool order).
//!   Nothing inside the pool ever reaches back into the cache, so no cycle
//!   exists.
//! - Both locks recover from poisoning instead of panicking, so one failed
//!   caller cannot wedge the pool for every other thread.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Index of a block inside [`PagedBlockPool`].
pub type BlockId = usize;

/// Errors returned by the pool and prefix cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagedError {
    /// The pool does not have enough free blocks; nothing was allocated.
    OutOfBlocks { requested: usize, available: usize },
    /// A block id is outside `0..capacity`.
    UnknownBlock(BlockId),
    /// The block is already free (double release).
    BlockNotInUse(BlockId),
    /// Empty / nonsensical pool configuration.
    InvalidConfig(String),
}

impl fmt::Display for PagedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PagedError::OutOfBlocks {
                requested,
                available,
            } => write!(
                f,
                "out of KV blocks: requested {requested}, available {available}"
            ),
            PagedError::UnknownBlock(id) => write!(f, "unknown KV block id {id}"),
            PagedError::BlockNotInUse(id) => write!(f, "KV block {id} is already free"),
            PagedError::InvalidConfig(msg) => write!(f, "invalid pool config: {msg}"),
        }
    }
}

impl std::error::Error for PagedError {}

#[derive(Clone, Copy, Debug, Default)]
struct BlockMeta {
    refcount: u32,
    in_use: bool,
}

struct PoolInner {
    blocks: Vec<BlockMeta>,
    free: VecDeque<BlockId>,
}

impl PoolInner {
    fn release_one(&mut self, id: BlockId) -> Result<bool, PagedError> {
        if id >= self.blocks.len() {
            return Err(PagedError::UnknownBlock(id));
        }
        let meta = &mut self.blocks[id];
        if !meta.in_use || meta.refcount == 0 {
            return Err(PagedError::BlockNotInUse(id));
        }
        meta.refcount -= 1;
        if meta.refcount == 0 {
            meta.in_use = false;
            self.free.push_back(id);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Snapshot of pool state, useful for telemetry and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub block_size: usize,
    pub capacity: usize,
    pub in_use: usize,
    pub free: usize,
    pub shared_blocks: usize,
    pub total_refs: usize,
}

/// Fixed-capacity paged KV block table.
pub struct PagedBlockPool {
    block_size: usize,
    inner: Mutex<PoolInner>,
}

impl PagedBlockPool {
    /// `block_size` tokens per block, `capacity` blocks total.
    pub fn new(block_size: usize, capacity: usize) -> Result<Self, PagedError> {
        if block_size == 0 {
            return Err(PagedError::InvalidConfig("block_size must be > 0".into()));
        }
        if capacity == 0 {
            return Err(PagedError::InvalidConfig("capacity must be > 0".into()));
        }
        let mut free = VecDeque::with_capacity(capacity);
        free.extend(0..capacity);
        Ok(Self {
            block_size,
            inner: Mutex::new(PoolInner {
                blocks: vec![BlockMeta::default(); capacity],
                free,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, PoolInner> {
        // A panic in another caller must not take the KV pool down with it.
        self.inner.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn capacity(&self) -> usize {
        self.lock().blocks.len()
    }

    /// Allocate `count` blocks atomically.
    ///
    /// Either all blocks are returned or nothing is allocated.
    pub fn alloc(&self, count: usize) -> Result<Vec<BlockId>, PagedError> {
        let mut inner = self.lock();
        if inner.free.len() < count {
            return Err(PagedError::OutOfBlocks {
                requested: count,
                available: inner.free.len(),
            });
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let id = inner.free.pop_front().expect("free list length checked");
            let meta = &mut inner.blocks[id];
            debug_assert!(!meta.in_use);
            meta.in_use = true;
            meta.refcount = 1;
            out.push(id);
        }
        Ok(out)
    }

    /// Add one reference per block (prefix sharing / forked sessions).
    pub fn share(&self, ids: &[BlockId]) -> Result<(), PagedError> {
        let mut inner = self.lock();
        // Validate first so sharing is all-or-nothing.
        for &id in ids {
            match inner.blocks.get(id) {
                Some(meta) if meta.in_use && meta.refcount > 0 => {}
                Some(_) => return Err(PagedError::BlockNotInUse(id)),
                None => return Err(PagedError::UnknownBlock(id)),
            }
        }
        for &id in ids {
            inner.blocks[id].refcount += 1;
        }
        Ok(())
    }

    /// Drop one reference per block; returns how many blocks became free.
    pub fn release(&self, ids: &[BlockId]) -> Result<usize, PagedError> {
        let mut inner = self.lock();
        // Validate first so a bad batch leaves refcounts untouched.
        for &id in ids {
            match inner.blocks.get(id) {
                Some(meta) if meta.in_use && meta.refcount > 0 => {}
                Some(_) => return Err(PagedError::BlockNotInUse(id)),
                None => return Err(PagedError::UnknownBlock(id)),
            }
        }
        let mut freed = 0;
        for &id in ids {
            if inner.release_one(id)? {
                freed += 1;
            }
        }
        Ok(freed)
    }

    pub fn refcount(&self, id: BlockId) -> Option<u32> {
        let inner = self.lock();
        inner
            .blocks
            .get(id)
            .filter(|meta| meta.in_use)
            .map(|meta| meta.refcount)
    }

    pub fn stats(&self) -> PoolStats {
        let inner = self.lock();
        let mut stats = PoolStats {
            block_size: self.block_size,
            capacity: inner.blocks.len(),
            free: inner.free.len(),
            ..PoolStats::default()
        };
        for meta in &inner.blocks {
            if meta.in_use {
                stats.in_use += 1;
                stats.total_refs += meta.refcount as usize;
                if meta.refcount > 1 {
                    stats.shared_blocks += 1;
                }
            }
        }
        stats
    }
}

/// Stable 64-bit FNV-1a hash over a token id sequence.
pub fn hash_prefix(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for byte in t.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

struct PrefixEntry {
    blocks: Vec<BlockId>,
    last_used: u64,
}

/// Hash map from prefix hash -> shared KV blocks, with LRU eviction.
///
/// `insert` and `lookup` take their own reference on the blocks; the caller
/// keeps whatever references it already had. Entries drop their reference
/// when replaced, evicted, or when the cache itself is dropped.
pub struct PrefixCache {
    pool: Arc<PagedBlockPool>,
    capacity: usize,
    tick: AtomicU64,
    entries: Mutex<HashMap<u64, PrefixEntry>>,
}

impl PrefixCache {
    pub fn new(pool: Arc<PagedBlockPool>, capacity: usize) -> Result<Self, PagedError> {
        if capacity == 0 {
            return Err(PagedError::InvalidConfig("cache capacity must be > 0".into()));
        }
        Ok(Self {
            pool,
            capacity,
            tick: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
        })
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<u64, PrefixEntry>> {
        self.entries
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed)
    }

    /// Store `blocks` under `hash`, sharing them with the cache.
    pub fn insert(&self, hash: u64, blocks: &[BlockId]) -> Result<(), PagedError> {
        let mut entries = self.lock();
        // Take the cache's reference before mutating any entry.
        self.pool.share(blocks)?;
        let now = self.next_tick();
        let replaced = entries.insert(
            hash,
            PrefixEntry {
                blocks: blocks.to_vec(),
                last_used: now,
            },
        );
        if let Some(old) = replaced {
            self.pool.release(old.blocks.as_slice())?;
        }
        while entries.len() > self.capacity {
            if let Some(victim) = entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            {
                if let Some(entry) = entries.remove(&victim) {
                    self.pool.release(entry.blocks.as_slice())?;
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Look up `hash`, returning the shared block list with a new reference.
    pub fn lookup(&self, hash: u64) -> Result<Option<Vec<BlockId>>, PagedError> {
        let mut entries = self.lock();
        let now = self.next_tick();
        match entries.get_mut(&hash) {
            Some(entry) => {
                self.pool.share(entry.blocks.as_slice())?;
                entry.last_used = now;
                Ok(Some(entry.blocks.clone()))
            }
            None => Ok(None),
        }
    }

    /// Evict least-recently-used entries until at most `keep` remain.
    pub fn evict_to(&self, keep: usize) -> Result<usize, PagedError> {
        let mut entries = self.lock();
        let mut removed = 0;
        while entries.len() > keep {
            let victim = match entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            {
                Some(k) => k,
                None => break,
            };
            if let Some(entry) = entries.remove(&victim) {
                self.pool.release(entry.blocks.as_slice())?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, hash: u64) -> bool {
        self.lock().contains_key(&hash)
    }
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        let entries = self
            .entries
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        for (_, entry) in entries.drain() {
            let _ = self.pool.release(entry.blocks.as_slice());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Barrier;

    #[test]
    fn alloc_release_roundtrip() {
        let pool = PagedBlockPool::new(16, 8).unwrap();
        let ids = pool.alloc(3).unwrap();
        assert_eq!(ids, vec![0, 1, 2]);
        let stats = pool.stats();
        assert_eq!(stats.in_use, 3);
        assert_eq!(stats.free, 5);
        assert_eq!(stats.total_refs, 3);
        assert_eq!(pool.release(&ids).unwrap(), 3);
        assert_eq!(pool.stats().in_use, 0);
        assert_eq!(pool.stats().free, 8);
        // The free list is FIFO, so untouched block 3 is handed out first;
        // released blocks are recycled once the remaining free ones are gone.
        assert_eq!(pool.alloc(1).unwrap(), vec![3]);
        assert_eq!(pool.alloc(7).unwrap(), vec![4, 5, 6, 7, 0, 1, 2]);
    }

    #[test]
    fn failed_alloc_is_atomic() {
        let pool = PagedBlockPool::new(8, 4).unwrap();
        pool.alloc(2).unwrap();
        let err = pool.alloc(3).unwrap_err();
        assert_eq!(
            err,
            PagedError::OutOfBlocks {
                requested: 3,
                available: 2
            }
        );
        assert_eq!(pool.stats().in_use, 2);
    }

    #[test]
    fn double_release_and_unknown_ids_are_rejected() {
        let pool = PagedBlockPool::new(8, 2).unwrap();
        let ids = pool.alloc(1).unwrap();
        pool.release(&ids).unwrap();
        assert_eq!(pool.release(&ids), Err(PagedError::BlockNotInUse(ids[0])));
        assert_eq!(pool.share(&[9]), Err(PagedError::UnknownBlock(9)));
    }

    #[test]
    fn sharing_keeps_block_alive_until_last_release() {
        let pool = Arc::new(PagedBlockPool::new(8, 4).unwrap());
        let ids = pool.alloc(2).unwrap();
        pool.share(&ids).unwrap();
        assert_eq!(pool.stats().shared_blocks, 2);
        assert_eq!(pool.refcount(ids[0]), Some(2));
        assert_eq!(pool.release(&ids).unwrap(), 0);
        assert_eq!(pool.refcount(ids[0]), Some(1));
        assert_eq!(pool.release(&ids).unwrap(), 2);
        assert_eq!(pool.stats().in_use, 0);
    }

    #[test]
    fn prefix_cache_shares_and_evicts_lru() {
        let pool = Arc::new(PagedBlockPool::new(4, 16).unwrap());
        let cache = PrefixCache::new(pool.clone(), 2).unwrap();

        let a = pool.alloc(1).unwrap();
        let b = pool.alloc(1).unwrap();
        let c = pool.alloc(1).unwrap();
        cache.insert(hash_prefix(&[1, 2, 3]), &a).unwrap();
        cache.insert(hash_prefix(&[4, 5, 6]), &b).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(pool.refcount(a[0]), Some(2));

        // Touch "a" so "b" becomes the LRU victim.
        let got = cache.lookup(hash_prefix(&[1, 2, 3])).unwrap().unwrap();
        assert_eq!(got, a);
        assert_eq!(pool.refcount(a[0]), Some(3));
        pool.release(&got).unwrap();

        cache.insert(hash_prefix(&[7, 8, 9]), &c).unwrap();
        assert_eq!(cache.len(), 2);
        assert!(!cache.contains(hash_prefix(&[4, 5, 6])));
        assert_eq!(pool.refcount(b[0]), Some(1)); // cache's ref gone, ours remains

        // Drop the cache: every cache-held reference is returned.
        drop(cache);
        assert_eq!(pool.refcount(a[0]), Some(1));
        assert_eq!(pool.refcount(c[0]), Some(1));
        pool.release(&a).unwrap();
        pool.release(&b).unwrap();
        pool.release(&c).unwrap();
        assert_eq!(pool.stats().in_use, 0);
    }

    #[test]
    fn concurrent_alloc_share_release_stress() {
        const THREADS: usize = 8;
        const CAPACITY: usize = 64;
        const ITERS: usize = 400;

        let pool = Arc::new(PagedBlockPool::new(32, CAPACITY).unwrap());
        let barrier = Arc::new(Barrier::new(THREADS));
        let leaks = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let pool = Arc::clone(&pool);
                let barrier = Arc::clone(&barrier);
                let leaks = Arc::clone(&leaks);
                scope.spawn(move || {
                    let mut state = 0x9e37_79b9_u64 ^ (t as u64);
                    barrier.wait();
                    for _ in 0..ITERS {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let want = (state as usize % 4) + 1;
                        let ids = match pool.alloc(want) {
                            Ok(ids) => ids,
                            // Exhaustion is allowed: another thread holds blocks.
                            Err(PagedError::OutOfBlocks { .. }) => continue,
                            Err(e) => panic!("unexpected alloc error: {e}"),
                        };
                        if state & 1 == 0 {
                            pool.share(&ids).expect("share live blocks");
                        }
                        let extra = if state & 2 == 0 { 1 } else { 0 };
                        for _ in 0..extra {
                            pool.share(&ids).expect("share live blocks");
                        }
                        // Release every reference we hold.
                        let total = 1 + if state & 1 == 0 { 1 } else { 0 } + extra;
                        for _ in 0..total {
                            pool.release(&ids).expect("release own reference");
                        }
                        if pool.stats().in_use > CAPACITY {
                            leaks.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });

        assert_eq!(leaks.load(Ordering::Relaxed), 0, "pool over capacity");
        let stats = pool.stats();
        assert_eq!(stats.in_use, 0, "leaked blocks: {stats:?}");
        assert_eq!(stats.total_refs, 0);
        assert_eq!(stats.free, CAPACITY);
    }

    #[test]
    fn concurrent_prefix_cache_lookups_are_leak_free() {
        const THREADS: usize = 6;
        let pool = Arc::new(PagedBlockPool::new(8, 32).unwrap());
        let cache = Arc::new(PrefixCache::new(pool.clone(), 8).unwrap());
        let barrier = Arc::new(Barrier::new(THREADS));

        // Seed a shared prefix the workers will race to look up.
        let seed = pool.alloc(2).unwrap();
        let shared_hash = hash_prefix(&[11, 12, 13, 14]);
        cache.insert(shared_hash, &seed).unwrap();
        pool.release(&seed).unwrap();

        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let pool = Arc::clone(&pool);
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    for i in 0..100usize {
                        let hash = if i % 2 == 0 {
                            shared_hash
                        } else {
                            hash_prefix(&[t as u32, i as u32])
                        };
                        if i % 3 == 0 && hash != shared_hash {
                            let own = pool.alloc(1).unwrap();
                            cache.insert(hash, &own).unwrap();
                            pool.release(&own).unwrap();
                        }
                        if let Some(ids) = cache.lookup(hash).unwrap() {
                            pool.release(&ids).unwrap();
                        }
                        if i % 17 == 0 {
                            cache.evict_to(4).unwrap();
                        }
                    }
                });
            }
        });

        assert!(cache.len() <= 8);
        drop(cache);
        let stats = pool.stats();
        assert_eq!(stats.in_use, 0, "cache leaked blocks: {stats:?}");
        assert_eq!(stats.total_refs, 0);
    }

    #[test]
    fn hash_prefix_is_stable_and_order_sensitive() {
        assert_eq!(hash_prefix(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(hash_prefix(&[1, 2, 3]), hash_prefix(&[1, 2, 3]));
        assert_ne!(hash_prefix(&[1, 2, 3]), hash_prefix(&[3, 2, 1]));
        assert_ne!(hash_prefix(&[1]), hash_prefix(&[1, 0]));
    }
}
