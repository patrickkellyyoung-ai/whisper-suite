//! ATLAS-103: multi-threaded `C = A @ B^T` dispatch, split by output rows.
//!
//! The tiled serial kernel lives in [`crate::ops::matmul`]. This module adds
//! the dispatch layer: rows of the output are partitioned across worker
//! threads, and each worker runs the *same* serial kernel over its own band of
//! `A` and its own disjoint slice of `C`.
//!
//! Why split by rows and not by tiles
//! ----------------------------------
//! A row band of `C` depends on exactly one contiguous band of `A` and on all
//! of `B`, which `&[f32]` shares immutably across threads. That makes the
//! parallel path free of locks, atomics and unsafe code: `std::thread::scope`
//! plus `chunks_mut`/`chunks` gives each worker a distinct `&mut [f32]`.
//!
//! Determinism
//! -----------
//! Each output element is still accumulated over the full `k` range in the
//! same order by the same kernel, so a parallel result is bit-identical to the
//! serial one for every worker count. There is no reduction tree, hence no
//! run-to-run or thread-count-dependent drift.

use std::fmt;
use std::thread;

use super::matmul::{matmul_bt_blocked, MatmulError, DEFAULT_BLOCK};

/// Upper bound on workers, regardless of what the caller asks for: a 300-way
/// spawn on an 8-core box makes this kernel slower, not faster.
pub const MAX_THREADS: usize = 32;

/// Why a parallel matmul was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParMatmulError {
    /// The serial kernel rejected the shapes.
    Matmul(MatmulError),
    /// `threads == 0` (nothing would compute the output).
    ZeroThreads,
    /// Requested more workers than [`MAX_THREADS`] allows.
    TooManyThreads { requested: usize, max: usize },
}

impl From<MatmulError> for ParMatmulError {
    fn from(err: MatmulError) -> Self {
        ParMatmulError::Matmul(err)
    }
}

impl fmt::Display for ParMatmulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParMatmulError::Matmul(err) => write!(f, "{err}"),
            ParMatmulError::ZeroThreads => write!(f, "thread count must be at least 1"),
            ParMatmulError::TooManyThreads { requested, max } => {
                write!(f, "{requested} threads requested, at most {max} allowed")
            }
        }
    }
}

impl std::error::Error for ParMatmulError {}

pub type Result<T> = std::result::Result<T, ParMatmulError>;

/// CPUs available to this process (1 when the platform will not say).
pub fn available_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Validate shapes/thread count once, before any worker exists.
fn validate(a: &[f32], b: &[f32], m: usize, k: usize, n: usize,
            threads: usize, block: usize) -> Result<()> {
    if threads == 0 {
        return Err(ParMatmulError::ZeroThreads);
    }
    if threads > MAX_THREADS {
        return Err(ParMatmulError::TooManyThreads { requested: threads, max: MAX_THREADS });
    }
    // Delegate the real shape/overflow checks to the serial kernel with a
    // tiny probe: block and shapes are validated identically there.
    matmul_bt_blocked(&[], &[], 0, 0, 0, block).map_err(ParMatmulError::Matmul)?;
    matmul_bt_blocked(a, b, m, k, n, block).map_err(ParMatmulError::Matmul)?;
    Ok(())
}

/// Rows handed to each worker: at least one, and never more workers than rows.
pub fn workers_for(m: usize, threads: usize) -> usize {
    if m == 0 || threads == 0 {
        return 0;
    }
    threads.min(m)
}

/// Rows per worker, rounded up so the last band may be shorter.
pub fn rows_per_worker(m: usize, workers: usize) -> usize {
    if workers == 0 {
        return 0;
    }
    m.div_ceil(workers)
}

/// Balanced `[start, end)` row range for `worker` of `workers`.
///
/// The remainder is spread over the first `m % workers` workers, one extra row
/// each, so no worker is idle while another has two bands' worth of rows.
/// Equal `chunks_mut` slicing cannot express that (5 rows over 4 workers would
/// produce only 3 chunks), hence the explicit ranges.
pub fn band_for(m: usize, workers: usize, worker: usize) -> (usize, usize) {
    if workers == 0 || worker >= workers {
        return (0, 0);
    }
    let base = m / workers;
    let extra = m % workers;
    let start = worker * base + worker.min(extra);
    let len = base + usize::from(worker < extra);
    (start, start + len)
}

/// Parallel `C = A @ B^T` with an explicit worker count and tile size.
///
/// Bit-identical to [`matmul_bt_blocked`] for the same inputs and block size.
pub fn matmul_bt_par_blocked(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
    block: usize,
) -> Result<Vec<f32>> {
    validate(a, b, m, k, n, threads, block)?;

    let mut c = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return Ok(c);
    }

    let workers = workers_for(m, threads);
    if workers <= 1 {
        // Nothing to gain from a thread; keep the call honest and simple.
        return Ok(matmul_bt_blocked(a, b, m, k, n, block)?);
    }

    // Carve disjoint output bands first. `mem::replace` moves the remaining
    // slice out so the tail borrow can outlive the split - all safe code, no
    // integrity hazards, and each band is provably non-overlapping.
    let mut bands: Vec<&mut [f32]> = Vec::with_capacity(workers);
    let mut c_rest: &mut [f32] = &mut c;
    for worker in 0..workers {
        let (start, end) = band_for(m, workers, worker);
        let owned = std::mem::replace(&mut c_rest, &mut []);
        let (band, tail) = owned.split_at_mut((end - start) * n);
        bands.push(band);
        c_rest = tail;
    }

    thread::scope(|scope| {
        for (worker, c_out) in bands.into_iter().enumerate() {
            let (start, end) = band_for(m, workers, worker);
            let rows_here = end - start;
            let a_band: &[f32] = &a[start * k..end * k];
            let b: &[f32] = b;
            scope.spawn(move || {
                // Shapes were validated above; each band is a well-formed
                // independent problem, so this cannot fail.
                let band = matmul_bt_blocked(a_band, b, rows_here, k, n, block)
                    .expect("validated row band must compute");
                c_out.copy_from_slice(&band);
            });
        }
    });

    Ok(c)
}

/// Parallel `C = A @ B^T` with the default tile size and worker count.
pub fn matmul_bt_par(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
    matmul_bt_par_blocked(a, b, m, k, n, available_threads(), DEFAULT_BLOCK)
}

#[cfg(test)]
mod tests {
    use super::super::matmul::{matmul_bt, matmul_bt_blocked};
    use super::*;

    fn lcg_values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn parallel_matches_serial_bit_for_bit_on_every_worker_count() {
        let (m, k, n) = (65usize, 33usize, 17usize); // ragged against a 32 tile
        let a = lcg_values(m * k, 42);
        let b = lcg_values(n * k, 7);
        let serial = matmul_bt(&a, &b, m, k, n).unwrap();

        for threads in [1usize, 2, 3, 4, 7, 8, 16] {
            let got = matmul_bt_par_blocked(&a, &b, m, k, n, threads, DEFAULT_BLOCK).unwrap();
            assert_eq!(got, serial, "threads={threads} drifted from the serial result");
            assert_eq!(got.len(), m * n);
        }
    }

    #[test]
    fn worker_bands_cover_every_row_exactly_once() {
        for m in [1usize, 2, 3, 5, 16, 17, 65, 100] {
            for threads in [1usize, 2, 3, 4, 8, 32] {
                let workers = workers_for(m, threads);
                assert_eq!(workers, threads.min(m));
                let rows = rows_per_worker(m, workers);
                let bands: Vec<(usize, usize)> =
                    (0..workers).map(|w| band_for(m, workers, w)).collect();
                // Contiguous, gapless, non-overlapping cover of 0..m.
                assert_eq!(bands.first().unwrap().0, 0, "m={m} threads={threads}");
                assert_eq!(bands.last().unwrap().1, m, "m={m} threads={threads}");
                for pair in bands.windows(2) {
                    assert_eq!(pair[0].1, pair[1].0, "gap or overlap at m={m} threads={threads}");
                }
                // Every worker works, and none exceeds the per-worker row cap.
                assert_eq!(bands.len(), workers, "m={m} threads={threads}");
                assert!(
                    bands.iter().all(|&(s, e)| e - s >= 1 && e - s <= rows),
                    "m={m} threads={threads}: {bands:?}"
                );
                assert_eq!(bands.iter().map(|&(s, e)| e - s).sum::<usize>(), m);
            }
        }
        assert_eq!(workers_for(0, 8), 0);
        assert_eq!(rows_per_worker(10, 0), 0);
        assert_eq!(band_for(5, 4, 4), (0, 0), "out-of-range worker gets nothing");
    }

    #[test]
    fn bands_are_balanced_for_awkward_row_counts() {
        // 5 rows over 4 workers must use all four: 2,1,1,1 - not 2,2,1.
        assert_eq!((0..4).map(|w| band_for(5, 4, w)).collect::<Vec<_>>(),
                   vec![(0, 2), (2, 3), (3, 4), (4, 5)]);
        // 7 over 3 -> 3,2,2.
        assert_eq!((0..3).map(|w| band_for(7, 3, w)).collect::<Vec<_>>(),
                   vec![(0, 3), (3, 5), (5, 7)]);
    }

    #[test]
    fn uneven_last_band_is_correct() {
        // m=10 over 3 workers -> bands of 4, 4, 2 rows.
        let (m, k, n) = (10usize, 9usize, 6usize);
        let a = lcg_values(m * k, 3);
        let b = lcg_values(n * k, 5);
        let serial = matmul_bt(&a, &b, m, k, n).unwrap();
        let got = matmul_bt_par_blocked(&a, &b, m, k, n, 3, DEFAULT_BLOCK).unwrap();
        assert_eq!(got, serial);
        // The interior values are real work, not a zero fill.
        assert!(got.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn repeated_runs_are_deterministic() {
        let (m, k, n) = (48usize, 40usize, 24usize);
        let a = lcg_values(m * k, 11);
        let b = lcg_values(n * k, 13);
        let first = matmul_bt_par_blocked(&a, &b, m, k, n, 4, 16).unwrap();
        for _ in 0..3 {
            assert_eq!(matmul_bt_par_blocked(&a, &b, m, k, n, 4, 16).unwrap(), first);
        }
        // A different tile size must agree too: band partitioning is
        // independent of the kernel's internal blocking.
        assert_eq!(matmul_bt_par_blocked(&a, &b, m, k, n, 4, 5).unwrap(), first);
    }

    #[test]
    fn more_workers_than_rows_clamps_to_rows() {
        let (m, k, n) = (2usize, 4usize, 3usize);
        let a = lcg_values(m * k, 21);
        let b = lcg_values(n * k, 22);
        let expected = matmul_bt(&a, &b, m, k, n).unwrap();
        assert_eq!(matmul_bt_par_blocked(&a, &b, m, k, n, 16, DEFAULT_BLOCK).unwrap(), expected);
    }

    #[test]
    fn degenerate_shapes_follow_the_serial_contract() {
        assert_eq!(matmul_bt_par_blocked(&[], &[], 3, 0, 4, 4, 32).unwrap(), vec![0.0; 12]);
        assert_eq!(matmul_bt_par_blocked(&[], &vec![0.0; 20], 0, 5, 4, 4, 32).unwrap(),
                   Vec::<f32>::new());
        assert_eq!(matmul_bt_par_blocked(&vec![0.0; 15], &[], 3, 5, 0, 4, 32).unwrap(),
                   Vec::<f32>::new());
    }

    #[test]
    fn bad_inputs_are_refused_before_any_thread_starts() {
        assert_eq!(
            matmul_bt_par_blocked(&[1.0, 2.0], &[1.0], 1, 2, 1, 4, 32),
            Err(ParMatmulError::Matmul(MatmulError::SliceLengthMismatch {
                which: "B", expected: 2, actual: 1,
            }))
        );
        assert_eq!(matmul_bt_par_blocked(&[1.0], &[1.0], 1, 1, 1, 0, 32),
                   Err(ParMatmulError::ZeroThreads));
        assert_eq!(
            matmul_bt_par_blocked(&[1.0], &[1.0], 1, 1, 1, MAX_THREADS + 1, 32),
            Err(ParMatmulError::TooManyThreads { requested: MAX_THREADS + 1, max: MAX_THREADS })
        );
        assert_eq!(
            matmul_bt_par_blocked(&[1.0], &[1.0], 1, 1, 1, 2, 0),
            Err(ParMatmulError::Matmul(MatmulError::ZeroBlock))
        );
    }

    #[test]
    fn auto_entry_point_agrees_with_serial() {
        let (m, k, n) = (33usize, 20usize, 12usize);
        let a = lcg_values(m * k, 99);
        let b = lcg_values(n * k, 98);
        let threads = available_threads();
        assert!(threads >= 1 && threads <= MAX_THREADS);
        assert_eq!(matmul_bt_par(&a, &b, m, k, n).unwrap(), matmul_bt(&a, &b, m, k, n).unwrap());
    }

    #[test]
    fn parallel_agrees_with_blocked_reference_at_other_blocks() {
        let (m, k, n) = (20usize, 17usize, 9usize);
        let a = lcg_values(m * k, 55);
        let b = lcg_values(n * k, 56);
        for block in [1usize, 7, 32, 1000] {
            let serial = matmul_bt_blocked(&a, &b, m, k, n, block).unwrap();
            let par = matmul_bt_par_blocked(&a, &b, m, k, n, 3, block).unwrap();
            assert_eq!(par, serial, "block={block}");
        }
    }
}
