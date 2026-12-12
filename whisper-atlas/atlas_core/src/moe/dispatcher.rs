//! ATLAS-369: multithreaded CPU sparse MoE dispatch.
//!
//! Two pieces:
//! - [`top_k_router`]: deterministic top-k selection over router logits with
//!   softmax-normalised gate weights (ties break to the lower expert id).
//! - [`dispatch_parallel`]: runs the selected experts on a scoped thread pool
//!   and accumulates in routed order, so the result matches the plain
//!   single-threaded loop exactly (same float addition order).
//!
//! Expert payloads are abstracted by [`ExpertWeights`]; [`DenseExperts`] is the
//! f32 reference bank and [`Iq4NlExperts`] is a packed IQ4_NL bank that
//! dequantizes each row on the fly through `quant::iq4_nl`.

use std::fmt;
use std::sync::Mutex;

use crate::quant::iq4_nl::{dequantize_iq4_nl, QK4_NL};

#[derive(Debug, Clone, PartialEq)]
pub enum DispatchError {
    NoExperts,
    ZeroTopK,
    TopKTooLarge { k: usize, experts: usize },
    DimMismatch { expected: usize, got: usize },
    BadPackedLayout(String),
    ZeroThreads,
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DispatchError::NoExperts => write!(f, "expert bank is empty"),
            DispatchError::ZeroTopK => write!(f, "top-k must be >= 1"),
            DispatchError::TopKTooLarge { k, experts } => {
                write!(f, "top-k {k} exceeds expert count {experts}")
            }
            DispatchError::DimMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            DispatchError::BadPackedLayout(msg) => write!(f, "bad packed expert layout: {msg}"),
            DispatchError::ZeroThreads => write!(f, "thread count must be >= 1"),
        }
    }
}

impl std::error::Error for DispatchError {}

/// One routed expert and its gate weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedExpert {
    pub expert: usize,
    pub weight: f32,
}

/// A bank of expert weight matrices with a per-expert GEMV.
pub trait ExpertWeights: Sync {
    fn num_experts(&self) -> usize;
    fn in_dim(&self) -> usize;
    fn out_dim(&self) -> usize;
    /// `out = W[expert] * x`, `W` is `out_dim x in_dim` row-major.
    fn gemv(&self, expert: usize, x: &[f32], out: &mut [f32]);
}

/// Select the `k` highest logits and softmax-normalise their weights.
pub fn top_k_router(logits: &[f32], k: usize) -> Result<Vec<RoutedExpert>, DispatchError> {
    if logits.is_empty() {
        return Err(DispatchError::NoExperts);
    }
    if k == 0 {
        return Err(DispatchError::ZeroTopK);
    }
    if k > logits.len() {
        return Err(DispatchError::TopKTooLarge {
            k,
            experts: logits.len(),
        });
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Descending logit, then ascending expert id for a stable tie-break.
    order.sort_by(|&a, &b| {
        logits[b]
            .total_cmp(&logits[a])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(k);

    let max = order
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(k);
    let mut sum = 0.0f32;
    for &i in &order {
        let e = (logits[i] - max).exp();
        sum += e;
        exps.push(e);
    }
    Ok(order
        .into_iter()
        .zip(exps)
        .map(|(expert, e)| RoutedExpert {
            expert,
            weight: e / sum,
        })
        .collect())
}

fn check_dims<B: ExpertWeights>(
    bank: &B,
    x: &[f32],
    routed: &[RoutedExpert],
    out: &[f32],
) -> Result<(), DispatchError> {
    if bank.in_dim() != x.len() {
        return Err(DispatchError::DimMismatch {
            expected: bank.in_dim(),
            got: x.len(),
        });
    }
    if bank.out_dim() != out.len() {
        return Err(DispatchError::DimMismatch {
            expected: bank.out_dim(),
            got: out.len(),
        });
    }
    for r in routed {
        if r.expert >= bank.num_experts() {
            return Err(DispatchError::DimMismatch {
                expected: bank.num_experts(),
                got: r.expert,
            });
        }
    }
    Ok(())
}

/// Single-threaded reference: accumulate `weight * W[e] * x` in routed order.
pub fn dispatch_reference<B: ExpertWeights>(
    bank: &B,
    x: &[f32],
    routed: &[RoutedExpert],
    out: &mut [f32],
) -> Result<(), DispatchError> {
    check_dims(bank, x, routed, out)?;
    out.fill(0.0);
    let mut tmp = vec![0.0f32; bank.out_dim()];
    for r in routed {
        bank.gemv(r.expert, x, &mut tmp);
        for (o, t) in out.iter_mut().zip(tmp.iter()) {
            *o += r.weight * *t;
        }
    }
    Ok(())
}

/// Parallel dispatch with an identical accumulation order to the reference.
///
/// Each worker computes whole expert GEMVs into its own slice of a per-expert
/// buffer (disjoint writes, no locks); the merge then runs serially in routed
/// order, so results are bit-identical to [`dispatch_reference`].
pub fn dispatch_parallel<B: ExpertWeights>(
    bank: &B,
    x: &[f32],
    routed: &[RoutedExpert],
    out: &mut [f32],
    threads: usize,
) -> Result<(), DispatchError> {
    check_dims(bank, x, routed, out)?;
    if threads == 0 {
        return Err(DispatchError::ZeroThreads);
    }
    if routed.is_empty() {
        out.fill(0.0);
        return Ok(());
    }
    let workers = threads.min(routed.len());
    let chunk_len = routed.len().div_ceil(workers);
    let mut partial: Vec<Vec<f32>> = vec![vec![0.0f32; bank.out_dim()]; routed.len()];

    std::thread::scope(|scope| {
        let mut start = 0usize;
        for chunk in partial.chunks_mut(chunk_len) {
            let base = start;
            start += chunk.len();
            let x = &x[..];
            let routed = routed;
            scope.spawn(move || {
                for (j, buf) in chunk.iter_mut().enumerate() {
                    bank.gemv(routed[base + j].expert, x, buf);
                }
            });
        }
    });

    out.fill(0.0);
    for (buf, r) in partial.iter().zip(routed.iter()) {
        for (o, v) in out.iter_mut().zip(buf.iter()) {
            *o += r.weight * *v;
        }
    }
    Ok(())
}

impl<T: ExpertWeights + Send + ?Sized> ExpertWeights for std::sync::Arc<T> {
    fn num_experts(&self) -> usize {
        (**self).num_experts()
    }
    fn in_dim(&self) -> usize {
        (**self).in_dim()
    }
    fn out_dim(&self) -> usize {
        (**self).out_dim()
    }
    fn gemv(&self, expert: usize, x: &[f32], out: &mut [f32]) {
        (**self).gemv(expert, x, out)
    }
}

/// Dense f32 expert bank (`num_experts * out_dim * in_dim` row-major).
pub struct DenseExperts {
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    weights: Vec<f32>,
}

impl DenseExperts {
    pub fn new(experts: usize, out_dim: usize, in_dim: usize, weights: Vec<f32>) -> Self {
        assert_eq!(weights.len(), experts * out_dim * in_dim, "dense bank size");
        Self {
            experts,
            out_dim,
            in_dim,
            weights,
        }
    }
}

impl ExpertWeights for DenseExperts {
    fn num_experts(&self) -> usize {
        self.experts
    }
    fn in_dim(&self) -> usize {
        self.in_dim
    }
    fn out_dim(&self) -> usize {
        self.out_dim
    }
    fn gemv(&self, expert: usize, x: &[f32], out: &mut [f32]) {
        let per_expert = self.out_dim * self.in_dim;
        let base = expert * per_expert;
        for r in 0..self.out_dim {
            let row = &self.weights[base + r * self.in_dim..base + (r + 1) * self.in_dim];
            out[r] = row.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
        }
    }
}

/// Expert bank whose weights are GGML IQ4_NL packed (18 B / 32 values).
///
/// Each expert is `out_dim` rows of `in_dim` values; `in_dim` must be a
/// multiple of 32 and every expert slice must be exactly
/// `out_dim * in_dim / 32 * 18` bytes.
pub struct Iq4NlExperts {
    rows: usize,
    cols: usize,
    packed: Vec<Vec<u8>>,
}

impl Iq4NlExperts {
    pub fn from_packed(rows: usize, cols: usize, packed: Vec<Vec<u8>>) -> Result<Self, DispatchError> {
        if cols % QK4_NL != 0 {
            return Err(DispatchError::BadPackedLayout(format!(
                "in_dim {cols} is not a multiple of {QK4_NL}"
            )));
        }
        if rows == 0 {
            return Err(DispatchError::BadPackedLayout("out_dim must be > 0".into()));
        }
        let expected = rows * (cols / QK4_NL) * 18;
        for (e, slice) in packed.iter().enumerate() {
            if slice.len() != expected {
                return Err(DispatchError::BadPackedLayout(format!(
                    "expert {e} has {} bytes, expected {expected}",
                    slice.len()
                )));
            }
        }
        Ok(Self { rows, cols, packed })
    }
}

impl ExpertWeights for Iq4NlExperts {
    fn num_experts(&self) -> usize {
        self.packed.len()
    }
    fn in_dim(&self) -> usize {
        self.cols
    }
    fn out_dim(&self) -> usize {
        self.rows
    }
    fn gemv(&self, expert: usize, x: &[f32], out: &mut [f32]) {
        let blocks_per_row = self.cols / QK4_NL;
        let bytes_per_row = blocks_per_row * 18;
        let mut deq = vec![0.0f32; self.cols];
        let slice = &self.packed[expert];
        for r in 0..self.rows {
            let row = &slice[r * bytes_per_row..(r + 1) * bytes_per_row];
            dequantize_iq4_nl(row, &mut deq).expect("layout validated on construction");
            out[r] = deq.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
        }
    }
}

/// Deterministic per-thread RNG for stress tests (xorshift64*).
#[cfg(test)]
fn next_rand(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn dense_bank(experts: usize, rows: usize, cols: usize) -> DenseExperts {
        let mut w = vec![0.0f32; experts * rows * cols];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 37 % 101) as f32 - 50.0) / 25.0;
        }
        DenseExperts::new(experts, rows, cols, w)
    }

    #[test]
    fn top_k_selects_best_and_normalises_weights() {
        let logits = [0.5f32, 2.0, -1.0, 1.0, 3.0];
        let routed = top_k_router(&logits, 2).unwrap();
        assert_eq!(routed.len(), 2);
        assert_eq!(routed[0].expert, 4);
        assert_eq!(routed[1].expert, 1);
        let sum: f32 = routed.iter().map(|r| r.weight).sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights sum {sum}");
        assert!(routed[0].weight > routed[1].weight);
    }

    #[test]
    fn top_k_ties_break_to_lower_expert_id() {
        let routed = top_k_router(&[2.0, 2.0, 2.0], 2).unwrap();
        assert_eq!(routed[0].expert, 0);
        assert_eq!(routed[1].expert, 1);
        assert!((routed[0].weight - 0.5).abs() < 1e-6);
    }

    #[test]
    fn router_rejects_bad_k() {
        assert_eq!(top_k_router(&[], 1), Err(DispatchError::NoExperts));
        assert_eq!(top_k_router(&[1.0], 0), Err(DispatchError::ZeroTopK));
        assert_eq!(
            top_k_router(&[1.0, 2.0], 3),
            Err(DispatchError::TopKTooLarge { k: 3, experts: 2 })
        );
    }

    #[test]
    fn parallel_matches_reference_exactly() {
        let bank = dense_bank(8, 6, 16);
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let routed = top_k_router(&[0.1, 0.9, -0.3, 1.7, 0.0, 2.2, -2.0, 0.4], 4).unwrap();

        let mut reference = vec![0.0f32; 6];
        dispatch_reference(&bank, &x, &routed, &mut reference).unwrap();

        for threads in [1usize, 2, 3, 8, 64] {
            let mut parallel = vec![0.0f32; 6];
            dispatch_parallel(&bank, &x, &routed, &mut parallel, threads).unwrap();
            assert_eq!(parallel, reference, "threads={threads}");
        }
        assert!(reference.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn iq4_nl_bank_dequantizes_known_values() {
        // 1 expert, 2 rows, 32 cols; d = 0.5, every nibble index 0 -> -127.
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        let expert: Vec<u8> = block.iter().copied().cycle().take(36).collect();
        let bank = Iq4NlExperts::from_packed(2, 32, vec![expert]).unwrap();
        let x = vec![1.0f32; 32];
        let mut out = vec![0.0f32; 2];
        bank.gemv(0, &x, &mut out);
        assert!((out[0] - (-2032.0)).abs() < 1e-3, "row0 = {}", out[0]);
        assert!((out[1] - (-2032.0)).abs() < 1e-3, "row1 = {}", out[1]);

        // Dispatch through the packed bank agrees with the reference path.
        let routed = vec![RoutedExpert { expert: 0, weight: 1.0 }];
        let mut reference = vec![0.0f32; 2];
        let mut parallel = vec![0.0f32; 2];
        dispatch_reference(&bank, &x, &routed, &mut reference).unwrap();
        dispatch_parallel(&bank, &x, &routed, &mut parallel, 4).unwrap();
        assert_eq!(reference, parallel);
    }

    #[test]
    fn rejects_bad_packed_and_dimensions() {
        assert!(Iq4NlExperts::from_packed(1, 30, vec![vec![0; 18]]).is_err());
        assert!(Iq4NlExperts::from_packed(1, 32, vec![vec![0; 17]]).is_err());
        let bank = dense_bank(2, 2, 2);
        let mut out = vec![0.0f32; 2];
        assert!(dispatch_parallel(&bank, &[1.0], &[], &mut out, 1).is_err());
        assert!(dispatch_parallel(&bank, &[1.0, 1.0], &[], &mut out, 0).is_err());
        assert!(dispatch_reference(
            &bank,
            &[1.0, 1.0],
            &[RoutedExpert { expert: 5, weight: 1.0 }],
            &mut out
        )
        .is_err());
    }

    #[test]
    fn concurrent_repeated_dispatch_matches_reference() {
        let bank = Arc::new(dense_bank(64, 32, 32));
        let x: Vec<f32> = (0..32).map(|i| ((i * 7 % 13) as f32 - 6.0) / 3.0).collect();
        let routed = top_k_router(
            &(0..64)
                .map(|i| ((i * 29 % 37) as f32 - 18.0) / 7.0)
                .collect::<Vec<_>>(),
            8,
        )
        .unwrap();

        let mut reference = vec![0.0f32; 32];
        dispatch_reference(&bank, &x, &routed, &mut reference).unwrap();

        let failures = Arc::new(Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for t in 0..8 {
                let bank = Arc::clone(&bank);
                let x = &x;
                let routed = &routed;
                let reference = &reference;
                let failures = Arc::clone(&failures);
                scope.spawn(move || {
                    let mut state = 0x1234_5678_u64 ^ (t as u64);
                    for _ in 0..50 {
                        let threads = (next_rand(&mut state) % 16) as usize + 1;
                        let mut got = vec![0.0f32; 32];
                        dispatch_parallel(&bank, x, routed, &mut got, threads).unwrap();
                        if got != *reference {
                            failures.lock().unwrap().push((t, threads));
                        }
                    }
                });
            }
        });
        assert!(
            failures.lock().unwrap().is_empty(),
            "mismatches: {:?}",
            failures.lock().unwrap()
        );
    }
}
