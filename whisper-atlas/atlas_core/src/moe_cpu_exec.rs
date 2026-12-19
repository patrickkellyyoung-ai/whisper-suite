//! SILICON-070: AVX2/Rust CPU MoE expert executor for RAM-offloaded experts.
//!
//! Cold experts live in pinned/plain RAM; this executor runs them on
//! CPU (the complement of the GPU-resident hot experts): SwiGLU FFNs
//! (`down(silu(gate·x) ⊙ (up·x))`) with a runtime-detected AVX2/FMA
//! dot-product path and a scalar fallback that produces results
//! agreeing to floating-point reassociation tolerance.  Routing is
//! reused from `crate::moe::dispatcher` (`top_k_router`,
//! `RoutedExpert`), so CPU experts drop into the same dispatch
//! semantics as the GPU banks.  Zero llama.cpp dependency.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::moe::dispatcher::{top_k_router, DispatchError, RoutedExpert};

/// One expert's SwiGLU matrices (row-major): gate/up are
/// `intermediate x hidden`, down is `hidden x intermediate`.
#[derive(Debug, Clone)]
pub struct RamExpert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

impl RamExpert {
    pub fn new(gate: Vec<f32>, up: Vec<f32>, down: Vec<f32>) -> Result<Self, DispatchError> {
        Ok(Self { gate, up, down })
    }
}

/// A bank of RAM-resident SwiGLU experts sharing hidden/intermediate dims.
#[derive(Debug)]
pub struct RamSwiGluBank {
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: Vec<RamExpert>,
    /// Execution counters (diagnostics / offload accounting).
    pub experts_executed: AtomicUsize,
    pub tokens_executed: AtomicUsize,
}

impl RamSwiGluBank {
    pub fn new(hidden: usize, intermediate: usize, experts: Vec<RamExpert>) -> Result<Self, DispatchError> {
        if hidden == 0 || intermediate == 0 {
            return Err(DispatchError::DimMismatch { expected: 1, got: 0 });
        }
        for e in experts.iter() {
            for (w, want) in [
                (e.gate.len(), intermediate * hidden),
                (e.up.len(), intermediate * hidden),
                (e.down.len(), hidden * intermediate),
            ] {
                if w != want {
                    return Err(DispatchError::DimMismatch { expected: want, got: w });
                }
            }
        }
        Ok(Self {
            hidden,
            intermediate,
            experts,
            experts_executed: AtomicUsize::new(0),
            tokens_executed: AtomicUsize::new(0),
        })
    }

    pub fn num_experts(&self) -> usize {
        self.experts.len()
    }

    fn expert(&self, idx: usize) -> Result<&RamExpert, DispatchError> {
        self.experts.get(idx).ok_or(DispatchError::DimMismatch {
            expected: self.experts.len(),
            got: idx,
        })
    }

    /// One expert FFN: `out = down(silu(gate·x) ⊙ (up·x))`.
    pub fn expert_ffn(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), DispatchError> {
        self.expert_ffn_impl(expert, x, out, use_avx2())
    }

    /// Scalar-only variant (tests compare the AVX2 path against this).
    pub fn expert_ffn_scalar(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), DispatchError> {
        self.expert_ffn_impl(expert, x, out, false)
    }

    fn expert_ffn_impl(
        &self,
        expert: usize,
        x: &[f32],
        out: &mut [f32],
        avx2: bool,
    ) -> Result<(), DispatchError> {
        let e = self.expert(expert)?;
        if x.len() != self.hidden {
            return Err(DispatchError::DimMismatch {
                expected: self.hidden,
                got: x.len(),
            });
        }
        if out.len() != self.hidden {
            return Err(DispatchError::DimMismatch {
                expected: self.hidden,
                got: out.len(),
            });
        }
        let inter = self.intermediate;
        let mut hidden_vec = vec![0.0f32; inter];
        for row in 0..inter {
            let g = dot(&e.gate[row * self.hidden..(row + 1) * self.hidden], x, avx2);
            let u = dot(&e.up[row * self.hidden..(row + 1) * self.hidden], x, avx2);
            hidden_vec[row] = silu(g) * u;
        }
        let mut acc = vec![0.0f32; self.hidden];
        for row in 0..self.hidden {
            acc[row] = dot(&e.down[row * inter..(row + 1) * inter], &hidden_vec, avx2);
        }
        out.copy_from_slice(&acc);
        self.experts_executed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Weighted sum over routed experts: `out = Σ w_e · FFN_e(x)`
    /// (identical accumulation semantics to `dispatch_reference`).
    pub fn execute(
        &self,
        x: &[f32],
        routed: &[RoutedExpert],
        out: &mut [f32],
    ) -> Result<(), DispatchError> {
        self.execute_impl(x, routed, out, use_avx2())
    }

    pub fn execute_scalar(
        &self,
        x: &[f32],
        routed: &[RoutedExpert],
        out: &mut [f32],
    ) -> Result<(), DispatchError> {
        self.execute_impl(x, routed, out, false)
    }

    fn execute_impl(
        &self,
        x: &[f32],
        routed: &[RoutedExpert],
        out: &mut [f32],
        avx2: bool,
    ) -> Result<(), DispatchError> {
        if x.len() != self.hidden {
            return Err(DispatchError::DimMismatch {
                expected: self.hidden,
                got: x.len(),
            });
        }
        if out.len() != self.hidden {
            return Err(DispatchError::DimMismatch {
                expected: self.hidden,
                got: out.len(),
            });
        }
        out.fill(0.0);
        let mut tmp = vec![0.0f32; self.hidden];
        for r in routed {
            self.expert_ffn_impl(r.expert, x, &mut tmp, avx2)?;
            for (o, t) in out.iter_mut().zip(tmp.iter()) {
                *o += r.weight * *t;
            }
        }
        self.tokens_executed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Route by logits (top-k softmax weights) then execute.
    pub fn execute_logits(
        &self,
        x: &[f32],
        logits: &[f32],
        k: usize,
        out: &mut [f32],
    ) -> Result<(), DispatchError> {
        let routed = top_k_router(logits, k)?;
        self.execute(x, &routed, out)
    }

    /// Batch of token rows (`seq_len x hidden`), each routed independently.
    pub fn execute_batch(
        &self,
        x: &[f32],
        routed_per_token: &[Vec<RoutedExpert>],
        out: &mut [f32],
    ) -> Result<(), DispatchError> {
        let h = self.hidden;
        if h == 0 || x.len() % h != 0 || out.len() != x.len() {
            return Err(DispatchError::DimMismatch {
                expected: x.len(),
                got: out.len(),
            });
        }
        let seq_len = x.len() / h;
        if routed_per_token.len() != seq_len {
            return Err(DispatchError::DimMismatch {
                expected: seq_len,
                got: routed_per_token.len(),
            });
        }
        for t in 0..seq_len {
            self.execute(
                &x[t * h..(t + 1) * h],
                &routed_per_token[t],
                &mut out[t * h..(t + 1) * h],
            )?;
        }
        Ok(())
    }

    pub fn stats(&self) -> (usize, usize) {
        (
            self.experts_executed.load(Ordering::Relaxed),
            self.tokens_executed.load(Ordering::Relaxed),
        )
    }
}

pub fn silu(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        x * e / (1.0 + e)
    }
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let chunks = n / 8;
    for i in 0..chunks {
        let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    // horizontal reduction of the 8 lanes
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_shuffle_ps(sum128, sum128, 0b01_00_11_10);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 0b01_01_01_01); // broadcast lane 1 (s1+s3)
    let mut total = _mm_cvtss_f32(_mm_add_ps(sums, shuf2));
    for i in (chunks * 8)..n {
        total += a[i] * b[i];
    }
    total
}

fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn dot(a: &[f32], b: &[f32], avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2 {
            // SAFETY: use_avx2() runtime-detected avx2+fma on this CPU.
            return unsafe { dot_avx2(a, b) };
        }
    }
    let _ = avx2;
    dot_scalar(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        }
    }

    fn bank(hidden: usize, inter: usize, experts: usize, seed: u64) -> RamSwiGluBank {
        let mut rnd = lcg(seed);
        let mut mk = |n: usize| (0..n).map(|_| rnd()).collect::<Vec<f32>>();
        let mut banks = Vec::new();
        for _ in 0..experts {
            banks.push(RamExpert {
                gate: mk(inter * hidden),
                up: mk(inter * hidden),
                down: mk(hidden * inter),
            });
        }
        RamSwiGluBank::new(hidden, inter, banks).unwrap()
    }

    fn manual_ffn(bank: &RamSwiGluBank, expert: usize, x: &[f32]) -> Vec<f32> {
        let e = &bank.experts[expert];
        let h = bank.hidden;
        let inter = bank.intermediate;
        let hid: Vec<f32> = (0..inter)
            .map(|r| {
                let g: f32 = e.gate[r * h..(r + 1) * h].iter().zip(x).map(|(a, b)| a * b).sum();
                let u: f32 = e.up[r * h..(r + 1) * h].iter().zip(x).map(|(a, b)| a * b).sum();
                silu(g) * u
            })
            .collect();
        (0..h)
            .map(|r| e.down[r * inter..(r + 1) * inter].iter().zip(&hid).map(|(a, b)| a * b).sum())
            .collect()
    }

    #[test]
    fn moe_cpu_avx2_dot_matches_scalar_random_lengths() {
        let mut rnd = lcg(7);
        for n in [16usize, 32, 48, 33] {
            let a: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let scalar = dot_scalar(&a, &b);
            let avx = dot(&a, &b, true);
            assert!((avx - scalar).abs() < 1e-3, "n={n} scalar={scalar} avx={avx}");
            assert!((avx - scalar).abs() < 1e-3, "n={n}");
        }
    }

    #[test]
    fn moe_cpu_single_expert_matches_manual_silu_ffn() {
        let bank = bank(4, 6, 3, 42);
        let x = vec![0.5, -1.0, 2.0, 0.25];
        let mut out = vec![0.0; 4];
        bank.expert_ffn(1, &x, &mut out).unwrap();
        let want = manual_ffn(&bank, 1, &x);
        for (a, b) in out.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn moe_cpu_avx2_matches_scalar() {
        let bank = bank(32, 48, 4, 7);
        let mut rnd = lcg(99);
        let x: Vec<f32> = (0..32).map(|_| rnd()).collect();
        let mut a = vec![0.0; 32];
        let mut b = vec![0.0; 32];
        bank.expert_ffn(2, &x, &mut a).unwrap();
        bank.expert_ffn_scalar(2, &x, &mut b).unwrap();
        for (u, v) in a.iter().zip(b.iter()) {
            assert!((u - v).abs() < 1e-3, "avx2 {u} vs scalar {v}");
        }
    }

    #[test]
    fn moe_cpu_routed_sum_and_logits_agree() {
        let bank = bank(8, 16, 5, 1234);
        let mut rnd = lcg(5);
        let x: Vec<f32> = (0..8).map(|_| rnd()).collect();
        let routed = vec![
            RoutedExpert { expert: 3, weight: 0.25 },
            RoutedExpert { expert: 0, weight: 0.75 },
        ];
        let mut out = vec![0.0; 8];
        bank.execute(&x, &routed, &mut out).unwrap();
        let e3 = manual_ffn(&bank, 3, &x);
        let e0 = manual_ffn(&bank, 0, &x);
        for i in 0..8 {
            let want = 0.25 * e3[i] + 0.75 * e0[i];
            assert!((out[i] - want).abs() < 1e-4, " routed sum mismatch at {i}");
        }
        // logits path picks the same top-2 experts (weights normalised)
        let logits = vec![2.0, -1.0, 0.5, 3.0, 0.0];
        let mut out2 = vec![0.0; 8];
        bank.execute_logits(&x, &logits, 2, &mut out2).unwrap();
        let routed2 = top_k_router(&logits, 2).unwrap();
        let mut out3 = vec![0.0; 8];
        bank.execute(&x, &routed2, &mut out3).unwrap();
        for (a, b) in out2.iter().zip(out3.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        let (experts_run, tokens) = bank.stats();
        assert!(experts_run >= 4 && tokens >= 2);
    }

    #[test]
    fn moe_cpu_batch_equals_per_token() {
        let bank = bank(4, 8, 3, 77);
        let x = vec![0.1, 0.2, 0.3, 0.4, -0.5, 1.5, -2.0, 0.0];
        let routed = vec![
            vec![RoutedExpert { expert: 0, weight: 1.0 }],
            vec![RoutedExpert { expert: 2, weight: 0.5 }, RoutedExpert { expert: 1, weight: 0.5 }],
        ];
        let mut batch_out = vec![0.0; 8];
        bank.execute_batch(&x, &routed, &mut batch_out).unwrap();
        let mut single = vec![0.0; 8];
        bank.execute(&x[0..4], &routed[0], &mut single[0..4]).unwrap();
        bank.execute(&x[4..8], &routed[1], &mut single[4..8]).unwrap();
        for (a, b) in batch_out.iter().zip(single.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn moe_cpu_errors_and_empty_routing() {
        let bank = bank(4, 8, 2, 9);
        let mut out = vec![0.0; 4];
        assert!(bank.execute(&[1.0, 2.0], &[], &mut out).is_err()); // bad x dim
        assert!(bank.execute(&[1.0; 4], &[], &mut vec![0.0; 3]).is_err()); // bad out dim
        assert!(bank
            .execute(&[1.0; 4], &[RoutedExpert { expert: 99, weight: 1.0 }], &mut out)
            .is_err());
        // empty routing zeroes the output
        out.iter_mut().for_each(|v| *v = 5.0);
        bank.execute(&[1.0; 4], &[], &mut out).unwrap();
        assert!(out.iter().all(|v| *v == 0.0));
        // bad bank construction
        assert!(RamSwiGluBank::new(0, 4, vec![]).is_err());
        assert!(RamSwiGluBank::new(
            4, 2,
            vec![RamExpert { gate: vec![0.0; 3], up: vec![0.0; 8], down: vec![0.0; 8] }]
        )
        .is_err());
    }
}
