//! ATLAS-116: contiguous per-layer KV cache for incremental decoding.
//!
//! Storage is one flat f32 buffer per layer per K/V tensor, laid out
//! `[position][head][head_dim]` with capacity for `max_len` positions, so
//! the populated prefix `0..len` is a single contiguous slice ready for
//! attention kernels - no gathering, no reallocation during decoding.
//!
//! Step-by-step decoding appends one position at a time ([`KvCache::append`]
//! / [`KvCache::append_all`]) and reads back ([`KvCache::keys_for_attention`])
//! exactly the K/V a full-sequence prefill would have produced; the test
//! suite proves incremental-vs-full causal attention equivalence within
//! 1e-4. Byte accounting is exact: capacity and live bytes follow from
//! `2 * layers * positions * n_heads * head_dim * 4`.
//!
//! All dimension products are checked, every accessor bounds-validates
//! layer/head/position, a full cache rejects appends with
//! [`KvCacheError::CacheFull`] instead of overwriting, and `reset()`
//! rewinds to position 0 for the next sequence.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvCacheError {
    /// A dimension (layers/heads/head_dim/max_len) was zero.
    ZeroDimension { what: &'static str },
    /// Dimension product overflowed usize.
    SizeOverflow,
    /// Layer index at or beyond n_layers.
    LayerOutOfRange { layer: usize, n_layers: usize },
    /// Head index at or beyond n_heads.
    HeadOutOfRange { head: usize, n_heads: usize },
    /// Position at or beyond the appended length (for reads) - reads only
    /// ever expose appended positions.
    PositionOutOfRange { position: usize, len: usize },
    /// Appending to a cache already at max_len.
    CacheFull { max_len: usize },
    /// K/V slice length != n_heads * head_dim.
    SliceLengthMismatch { expected: usize, actual: usize },
    /// append_all got a different number of (k, v) pairs than n_layers.
    LayerCountMismatch { expected: usize, actual: usize },
    /// truncate target beyond the current length.
    TruncateBeyondLen { target: usize, len: usize },
}

impl fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvCacheError::ZeroDimension { what } => write!(f, "KV cache {what} must be non-zero"),
            KvCacheError::SizeOverflow => write!(f, "KV cache dimension product overflows usize"),
            KvCacheError::LayerOutOfRange { layer, n_layers } => {
                write!(f, "layer {layer} out of range (n_layers={n_layers})")
            }
            KvCacheError::HeadOutOfRange { head, n_heads } => {
                write!(f, "head {head} out of range (n_heads={n_heads})")
            }
            KvCacheError::PositionOutOfRange { position, len } => {
                write!(f, "position {position} beyond appended length {len}")
            }
            KvCacheError::CacheFull { max_len } => {
                write!(f, "KV cache is full at max_len={max_len}; reset() before reuse")
            }
            KvCacheError::SliceLengthMismatch { expected, actual } => {
                write!(f, "K/V slice has {actual} elements, expected {expected} (n_heads*head_dim)")
            }
            KvCacheError::LayerCountMismatch { expected, actual } => {
                write!(f, "append_all got {actual} layer pairs, expected {expected}")
            }
            KvCacheError::TruncateBeyondLen { target, len } => {
                write!(f, "cannot truncate to {target}: only {len} positions appended")
            }
        }
    }
}

impl std::error::Error for KvCacheError {}

pub type Result<T> = std::result::Result<T, KvCacheError>;

/// Fixed-capacity contiguous KV cache across all transformer layers.
pub struct KvCache {
    n_layers: usize,
    n_heads: usize,
    head_dim: usize,
    max_len: usize,
    /// [layer][position][head][dim], capacity max_len positions per layer.
    keys: Vec<f32>,
    values: Vec<f32>,
    len: usize,
    /// Which layers have written the in-progress position (`len`).
    /// The position only becomes visible (len += 1) once every layer
    /// has written it, so per-layer append() loops stay consistent.
    step_filled: Vec<bool>,
}

impl KvCache {
    /// Allocate a cache for `n_layers` layers, `n_heads` heads of width
    /// `head_dim`, holding at most `max_len` positions. All dimensions
    /// must be non-zero; the total element count fits in `usize`
    /// (checked) and in `u64` byte accounting.
    pub fn new(n_layers: usize, n_heads: usize, head_dim: usize, max_len: usize) -> Result<Self> {
        for (what, dim) in [
            ("n_layers", n_layers),
            ("n_heads", n_heads),
            ("head_dim", head_dim),
            ("max_len", max_len),
        ] {
            if dim == 0 {
                return Err(KvCacheError::ZeroDimension { what });
            }
        }
        let per_layer = n_heads
            .checked_mul(head_dim)
            .and_then(|v| v.checked_mul(max_len))
            .ok_or(KvCacheError::SizeOverflow)?;
        let total = n_layers
            .checked_mul(per_layer)
            .ok_or(KvCacheError::SizeOverflow)?;
        Ok(KvCache {
            n_layers,
            n_heads,
            head_dim,
            max_len,
            keys: vec![0.0; total],
            values: vec![0.0; total],
            len: 0,
            step_filled: vec![false; n_layers],
        })
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Positions appended so far (same for every layer).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Positions still available before [`KvCacheError::CacheFull`].
    pub fn remaining(&self) -> usize {
        self.max_len - self.len
    }

    /// Total storage bytes (K and V, all layers, full capacity).
    pub fn capacity_bytes(&self) -> u64 {
        (self.keys.len() as u64 + self.values.len() as u64) * 4
    }

    /// Bytes of appended data currently in use.
    pub fn live_bytes(&self) -> u64 {
        self.capacity_bytes() * self.len as u64 / self.max_len as u64
    }

    fn layer_stride(&self) -> usize {
        self.max_len * self.n_heads * self.head_dim
    }

    fn check_layer(&self, layer: usize) -> Result<()> {
        if layer >= self.n_layers {
            return Err(KvCacheError::LayerOutOfRange { layer, n_layers: self.n_layers });
        }
        Ok(())
    }

    /// Append one position's K/V for a single layer at the in-progress
    /// position (`len`). The position becomes visible to readers only
    /// once every layer has appended it (then `len` advances), which
    /// keeps per-layer append loops - and single-layer caches -
    /// consistent. Returns the position being written.
    pub fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<usize> {
        self.check_layer(layer)?;
        let expect = self.n_heads * self.head_dim;
        if k.len() != expect {
            return Err(KvCacheError::SliceLengthMismatch { expected: expect, actual: k.len() });
        }
        if v.len() != expect {
            return Err(KvCacheError::SliceLengthMismatch { expected: expect, actual: v.len() });
        }
        if self.len >= self.max_len {
            return Err(KvCacheError::CacheFull { max_len: self.max_len });
        }
        let pos = self.len;
        self.write(layer, pos, k, v);
        self.step_filled[layer] = true;
        if self.step_filled.iter().all(|&f| f) {
            self.step_filled.iter_mut().for_each(|f| *f = false);
            self.len += 1;
        }
        Ok(pos)
    }

    fn write(&mut self, layer: usize, position: usize, k: &[f32], v: &[f32]) {
        let stride = self.layer_stride();
        let base = layer * stride + position * self.n_heads * self.head_dim;
        let n = k.len();
        self.keys[base..base + n].copy_from_slice(k);
        self.values[base..base + n].copy_from_slice(v);
    }

    /// Append one position across ALL layers atomically: every (k, v)
    /// pair is validated before anything is written, so a bad layer
    /// leaves the cache untouched. Returns the position written.
    pub fn append_all(&mut self, kv: &[(&[f32], &[f32])]) -> Result<usize> {
        if kv.len() != self.n_layers {
            return Err(KvCacheError::LayerCountMismatch { expected: self.n_layers, actual: kv.len() });
        }
        let expect = self.n_heads * self.head_dim;
        for (k, v) in kv {
            if k.len() != expect {
                return Err(KvCacheError::SliceLengthMismatch { expected: expect, actual: k.len() });
            }
            if v.len() != expect {
                return Err(KvCacheError::SliceLengthMismatch { expected: expect, actual: v.len() });
            }
        }
        if self.len >= self.max_len {
            return Err(KvCacheError::CacheFull { max_len: self.max_len });
        }
        let pos = self.len;
        for (layer, (k, v)) in kv.iter().enumerate() {
            self.write(layer, pos, k, v);
        }
        self.step_filled.iter_mut().for_each(|f| *f = false);
        self.len += 1;
        Ok(pos)
    }

    /// Rewind to position 0 (capacity retained, accounting resets).
    pub fn reset(&mut self) {
        self.len = 0;
        self.step_filled.iter_mut().for_each(|f| *f = false);
    }

    /// Roll back to `new_len` positions (e.g. after a rejected step).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.len {
            return Err(KvCacheError::TruncateBeyondLen { target: new_len, len: self.len });
        }
        self.len = new_len;
        self.step_filled.iter_mut().for_each(|f| *f = false);
        Ok(())
    }

    fn head_slice<'a>(&self, buf: &'a [f32], layer: usize, position: usize, head: usize) -> Result<&'a [f32]> {
        self.check_layer(layer)?;
        if head >= self.n_heads {
            return Err(KvCacheError::HeadOutOfRange { head, n_heads: self.n_heads });
        }
        if position >= self.len {
            return Err(KvCacheError::PositionOutOfRange { position, len: self.len });
        }
        let base = layer * self.layer_stride() + (position * self.n_heads + head) * self.head_dim;
        Ok(&buf[base..base + self.head_dim])
    }

    /// Key vector for (layer, position, head); positions are limited to
    /// appended ones.
    pub fn key(&self, layer: usize, position: usize, head: usize) -> Result<&[f32]> {
        self.head_slice(&self.keys, layer, position, head)
    }

    /// Value vector for (layer, position, head).
    pub fn value(&self, layer: usize, position: usize, head: usize) -> Result<&[f32]> {
        self.head_slice(&self.values, layer, position, head)
    }

    /// Contiguous populated K prefix for attention: `[0..len]` positions
    /// laid out `[position][head][head_dim]` for one layer.
    pub fn keys_for_attention(&self, layer: usize) -> Result<&[f32]> {
        self.check_layer(layer)?;
        let start = layer * self.layer_stride();
        let n = self.len * self.n_heads * self.head_dim;
        Ok(&self.keys[start..start + n])
    }

    /// Contiguous populated V prefix for attention (see keys variant).
    pub fn values_for_attention(&self, layer: usize) -> Result<&[f32]> {
        self.check_layer(layer)?;
        let start = layer * self.layer_stride();
        let n = self.len * self.n_heads * self.head_dim;
        Ok(&self.values[start..start + n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_and_byte_accounting() {
        let cache = KvCache::new(2, 4, 8, 16).unwrap();
        // 2 tensors * 2 layers * 16 pos * 4 heads * 8 dim * 4 bytes = 8192
        assert_eq!(cache.capacity_bytes(), 8192);
        assert_eq!(cache.live_bytes(), 0);
        assert!(cache.is_empty());
        assert_eq!(cache.remaining(), 16);

        let mut cache = cache;
        let kv: Vec<(Vec<f32>, Vec<f32>)> = (0..2)
            .map(|l| (vec![l as f32; 32], vec![-l as f32; 32]))
            .collect();
        let pairs: Vec<(&[f32], &[f32])> = kv.iter().map(|(k, v)| (k.as_slice(), v.as_slice())).collect();
        assert_eq!(cache.append_all(&pairs).unwrap(), 0);
        assert_eq!(cache.len(), 1);
        // 2 * 2 layers * 1 pos * 4 heads * 8 dim * 4 B = 512
        assert_eq!(cache.live_bytes(), 512);
        assert_eq!(cache.remaining(), 15);
    }

    #[test]
    fn append_read_and_attention_views() {
        let mut cache = KvCache::new(2, 2, 3, 4).unwrap();
        // position 0
        let k0l0 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let v0l0 = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let k0l1 = vec![-1.0; 6];
        let v0l1 = vec![-2.0; 6];
        cache.append_all(&[(&k0l0, &v0l0), (&k0l1, &v0l1)]).unwrap();
        // position 1
        let k1l0: Vec<f32> = (10..16).map(|x| x as f32).collect();
        let v1l0: Vec<f32> = (60..66).map(|x| x as f32).collect();
        cache.append_all(&[(&k1l0, &v1l0), (&k0l1, &v0l1)]).unwrap();

        assert_eq!(cache.key(0, 0, 1).unwrap(), &[4.0, 5.0, 6.0]);
        assert_eq!(cache.value(0, 1, 0).unwrap(), &[60.0, 61.0, 62.0]);
        assert_eq!(cache.key(1, 1, 0).unwrap(), &[-1.0, -1.0, -1.0]);
        // Attention views are the contiguous populated prefixes.
        let keys = cache.keys_for_attention(0).unwrap();
        assert_eq!(keys.len(), 2 * 2 * 3);
        assert_eq!(&keys[0..6], &k0l0[..]);
        assert_eq!(&keys[6..12], &k1l0[..]);
        assert_eq!(cache.values_for_attention(1).unwrap().len(), 12);
        // Unappended positions are not readable.
        assert!(matches!(cache.key(0, 2, 0),
                         Err(KvCacheError::PositionOutOfRange { position: 2, len: 2 })));
    }

    #[test]
    fn full_cache_reset_and_truncate() {
        let mut cache = KvCache::new(1, 1, 2, 2).unwrap();
        let one = [1.0f32, 2.0];
        assert_eq!(cache.append(0, &one, &one).unwrap(), 0);
        assert_eq!(cache.append(0, &one, &one).unwrap(), 1);
        assert_eq!(cache.append(0, &one, &one), Err(KvCacheError::CacheFull { max_len: 2 }));

        cache.truncate(1).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.append(0, &[9.0, 9.0], &[8.0, 8.0]).unwrap(), 1);
        assert_eq!(cache.key(0, 1, 0).unwrap(), &[9.0, 9.0], "rolled-back slot overwritten");
        assert_eq!(cache.truncate(5), Err(KvCacheError::TruncateBeyondLen { target: 5, len: 2 }));

        cache.reset();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.live_bytes(), 0);
        assert!(cache.keys_for_attention(0).unwrap().is_empty());
        assert_eq!(cache.append(0, &one, &one).unwrap(), 0);
    }

    #[test]
    fn append_all_is_atomic_on_bad_layer() {
        let mut cache = KvCache::new(2, 1, 2, 4).unwrap();
        let good = [1.0f32, 2.0];
        let bad = [1.0f32]; // wrong length for layer 1
        assert_eq!(cache.append_all(&[(&good, &good), (&bad, &good)]),
                   Err(KvCacheError::SliceLengthMismatch { expected: 2, actual: 1 }));
        assert_eq!(cache.len(), 0, "nothing written when any layer is invalid");
        assert_eq!(cache.append_all(&[(&good, &good)]),
                   Err(KvCacheError::LayerCountMismatch { expected: 2, actual: 1 }));
        assert_eq!(cache.len(), 0);

        // Per-layer append: the position is invisible until every layer
        // has written it, then len advances exactly once.
        assert_eq!(cache.append(0, &good, &good).unwrap(), 0);
        assert_eq!(cache.len(), 0, "partial step must not be visible");
        assert!(matches!(cache.key(0, 0, 0),
                         Err(KvCacheError::PositionOutOfRange { position: 0, len: 0 })));
        assert_eq!(cache.append(1, &good, &good).unwrap(), 0);
        assert_eq!(cache.len(), 1, "completed step advances len once");
        assert_eq!(cache.key(1, 0, 0).unwrap(), &good[..]);
    }

    #[test]
    fn incremental_decode_matches_full_prefill_attention() {
        // Single layer/head, dim 4, seq 6. Deterministic patterned Q/K/V.
        let (dim, seq) = (4usize, 6usize);
        let pat = |seed: f32, t: usize, i: usize| -> f32 {
            (((t * 7 + i * 3) as f32) * 0.37 + seed).sin()
        };
        let ks: Vec<Vec<f32>> = (0..seq).map(|t| (0..dim).map(|i| pat(0.3, t, i)).collect()).collect();
        let vs: Vec<Vec<f32>> = (0..seq).map(|t| (0..dim).map(|i| pat(1.7, t, i)).collect()).collect();
        let qs: Vec<Vec<f32>> = (0..seq).map(|t| (0..dim).map(|i| pat(2.9, t, i)).collect()).collect();

        fn attend(q: &[f32], keys: &[Vec<f32>], vals: &[Vec<f32>]) -> Vec<f32> {
            let dim = q.len();
            let scale = (dim as f32).sqrt();
            let scores: Vec<f32> = keys.iter().map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale).collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut out = vec![0.0f32; dim];
            for (e, v) in exps.iter().zip(vals) {
                for d in 0..dim {
                    out[d] += e / sum * v[d];
                }
            }
            out
        }

        let mut cache = KvCache::new(1, 1, dim, seq).unwrap();
        for t in 0..seq {
            // Incremental path: append step t, then attend over the cache.
            assert_eq!(cache.append(0, &ks[t], &vs[t]).unwrap(), t);
            let cached_k: Vec<Vec<f32>> = (0..cache.len()).map(|p| cache.key(0, p, 0).unwrap().to_vec()).collect();
            let cached_v: Vec<Vec<f32>> = (0..cache.len()).map(|p| cache.value(0, p, 0).unwrap().to_vec()).collect();
            let via_cache = attend(&qs[t], &cached_k, &cached_v);
            // Full prefill path: causal attention over the same prefix.
            let full = attend(&qs[t], &ks[..=t], &vs[..=t]);
            for d in 0..dim {
                let err = (via_cache[d] - full[d]).abs();
                assert!(err <= 1e-4, "t={t} dim={d}: cache {via_cache:?} vs full {full:?} err {err}");
            }
            // Contiguous attention view length tracks the prefix.
            assert_eq!(cache.keys_for_attention(0).unwrap().len(), (t + 1) * dim);
        }
    }

    #[test]
    fn construction_and_accessor_errors() {
        assert!(matches!(KvCache::new(0, 1, 1, 1), Err(KvCacheError::ZeroDimension { .. })));
        assert!(matches!(KvCache::new(1, 0, 1, 1), Err(KvCacheError::ZeroDimension { .. })));
        assert!(matches!(KvCache::new(1, 1, 0, 1), Err(KvCacheError::ZeroDimension { .. })));
        assert!(matches!(KvCache::new(1, 1, 1, 0), Err(KvCacheError::ZeroDimension { .. })));
        assert!(matches!(KvCache::new(usize::MAX, 2, 2, 2), Err(KvCacheError::SizeOverflow)));

        let mut cache = KvCache::new(2, 3, 4, 8).unwrap();
        assert_eq!(cache.append(2, &[0.0; 12], &[0.0; 12]),
                   Err(KvCacheError::LayerOutOfRange { layer: 2, n_layers: 2 }));
        assert_eq!(cache.append(0, &[0.0; 11], &[0.0; 12]),
                   Err(KvCacheError::SliceLengthMismatch { expected: 12, actual: 11 }));
        cache.append_all(&[(&[1.0; 12], &[0.0; 12]), (&[2.0; 12], &[0.0; 12])]).unwrap();
        assert_eq!(cache.key(0, 0, 3), Err(KvCacheError::HeadOutOfRange { head: 3, n_heads: 3 }));
        assert_eq!(cache.keys_for_attention(9),
                   Err(KvCacheError::LayerOutOfRange { layer: 9, n_layers: 2 }));
    }
}
