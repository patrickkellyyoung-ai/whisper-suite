//! ATLAS-107: numerically stable Softmax and causal masking CPU kernels.
//!
//! Everything here exists for one reason: attention logits can be huge, and the
//! naive `exp(x) / sum(exp(x))` turns a perfectly good model into `inf / inf`
//! (NaN) the moment a logit passes ~88 in `f32`. The kernels in this module
//! subtract the row maximum before exponentiating, so the largest exponent is
//! always `exp(0) = 1` and the row can never overflow.
//!
//! Masked positions are written as `f32::NEG_INFINITY`, and `exp(-inf) = 0`, so
//! they receive exactly zero probability - not a small one. A row whose every
//! position is masked (which real causal decoding produces for padded query
//! slots) resolves to all zeros instead of `0/0` NaN: "no attention paid" is a
//! well-defined answer, NaN is not.
//!
//! Two inputs are also treated as infinities rather than ordinary numbers:
//!
//! * `+inf` in a row is not arithmetic noise, it is a saturated upstream value.
//!   Its mass is shared evenly between the `+inf` positions and every finite
//!   position gets `0.0`, which is the limit of the softmax as that logit grows.
//! * `NaN` is never silently propagated: it is an `Err`, because a NaN score
//!   means the caller's graph is already broken and hiding it here would move
//!   the failure hundreds of layers away from its cause.
//!
//! Layouts are flat and row-major, matching `ops::matmul`: `scores[row * cols + j]`.
//! For causal masking, `offset` is the absolute position of the first query row
//! (`0` for a fresh prompt, `len(past)` for a KV-cached decode step), so query
//! row `i` sits at absolute position `offset + i` and may attend to every key
//! `j <= offset + i`.

use std::fmt;

/// Masked-out logit value. `exp(-inf) == 0.0`, which is what makes the mask exact.
pub const NEG_INF: f32 = f32::NEG_INFINITY;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SoftmaxError {
    /// A flat buffer does not hold `rows * cols` elements.
    LengthMismatch { expected: usize, actual: usize },
    /// A row must have at least one column.
    ZeroColumns,
    /// `rows * cols` overflowed `usize`.
    SizeOverflow { which: &'static str },
    /// A NaN input: reported with its flat index and raw bits (f32 has no Eq).
    NanInput { index: usize, bits: u32 },
}

impl fmt::Display for SoftmaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SoftmaxError::LengthMismatch { expected, actual } => {
                write!(f, "buffer has {actual} elements, expected {expected}")
            }
            SoftmaxError::ZeroColumns => write!(f, "softmax row has zero columns"),
            SoftmaxError::SizeOverflow { which } => {
                write!(f, "{which} size overflows usize")
            }
            SoftmaxError::NanInput { index, bits } => write!(
                f,
                "NaN logit at index {index} (f32 bits {bits:#010x}); refusing to propagate it"
            ),
        }
    }
}

impl std::error::Error for SoftmaxError {}

pub type Result<T> = std::result::Result<T, SoftmaxError>;

/// Reject a `rows x cols` shape that cannot describe a real buffer.
fn check_shape(rows: usize, cols: usize) -> Result<usize> {
    if cols == 0 {
        return Err(SoftmaxError::ZeroColumns);
    }
    rows.checked_mul(cols)
        .ok_or(SoftmaxError::SizeOverflow { which: "scores" })
}

/// Reject a flat buffer whose length disagrees with its stated shape.
fn check_len(len: usize, rows: usize, cols: usize) -> Result<()> {
    let expected = check_shape(rows, cols)?;
    if len != expected {
        return Err(SoftmaxError::LengthMismatch { expected, actual: len });
    }
    Ok(())
}

/// Turn one row of logits into probabilities, in place.
///
/// `scratch` is reused between calls so a batched softmax allocates once, not
/// once per row. It is grown as needed and its previous contents are ignored.
fn normalize_row(row: &mut [f32], scratch: &mut Vec<f64>) -> Result<()> {
    if row.is_empty() {
        return Ok(());
    }

    let mut positives = 0usize;
    let mut max_logit = f32::NEG_INFINITY;
    let mut saw_any_value = false;

    for (index, &value) in row.iter().enumerate() {
        if value.is_nan() {
            return Err(SoftmaxError::NanInput { index, bits: value.to_bits() });
        }
        if value == f32::INFINITY {
            positives += 1;
            continue;
        }
        // Includes -inf: a fully masked row records no finite maximum.
        saw_any_value = true;
        if value > max_logit {
            max_logit = value;
        }
    }

    // `+inf` saturates: only the infinite positions survive the limit.
    if positives > 0 {
        let share = 1.0f32 / positives as f32;
        for value in row.iter_mut() {
            *value = if *value == f32::INFINITY { share } else { 0.0 };
        }
        return Ok(());
    }

    // Every position masked (or the row was empty of real numbers): no mass.
    if !saw_any_value || max_logit == f32::NEG_INFINITY {
        for value in row.iter_mut() {
            *value = 0.0;
        }
        return Ok(());
    }

    // Finite path. Exponents are accumulated in f64 so a long row does not lose
    // the small tail terms to float rounding; only the final write is f32.
    scratch.clear();
    scratch.reserve(row.len());
    let mut sum = 0.0f64;
    for &value in row.iter() {
        // value - max <= 0, so this can never overflow. -inf - finite = -inf,
        // and exp(-inf) = 0 exactly, which is the masked-position behaviour.
        let e = (f64::from(value) - f64::from(max_logit)).exp();
        sum += e;
        scratch.push(e);
    }

    // sum >= exp(0) = 1 because the maximum term is always present. The guard
    // is belt-and-braces for a future edit that breaks that invariant.
    if !(sum > 0.0) || !sum.is_finite() {
        for value in row.iter_mut() {
            *value = 0.0;
        }
        return Ok(());
    }

    for (value, &e) in row.iter_mut().zip(scratch.iter()) {
        *value = (e / sum) as f32;
    }
    Ok(())
}

/// Max-subtracted softmax of a single row, in place.
///
/// Sums to `1.0` (within `f32` rounding) whenever at least one entry is finite
/// or `+inf`; an all-`-inf` row becomes all zeros. NaN is an `Err`.
pub fn softmax_inplace(row: &mut [f32]) -> Result<()> {
    let mut scratch = Vec::new();
    normalize_row(row, &mut scratch)
}

/// Max-subtracted softmax of a single row, returning a new vector.
pub fn softmax(row: &[f32]) -> Result<Vec<f32>> {
    let mut out = row.to_vec();
    softmax_inplace(&mut out)?;
    Ok(out)
}

/// Softmax every row of a flat row-major `rows x cols` buffer, in place.
pub fn softmax_rows_inplace(scores: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    check_len(scores.len(), rows, cols)?;
    let mut scratch = Vec::with_capacity(cols);
    for row in scores.chunks_mut(cols) {
        normalize_row(row, &mut scratch)?;
    }
    Ok(())
}

/// Multiply every score by `scale` in place.
///
/// This is the `1 / sqrt(head_dim)` step an attention block does before the
/// softmax. Non-finite results are *not* masked away here: scaling `-inf` by a
/// positive number stays `-inf`, which is exactly what the following softmax
/// expects, and a NaN produced by scaling is left for the softmax to reject.
pub fn scale_inplace(scores: &mut [f32], scale: f32) {
    for value in scores.iter_mut() {
        *value *= scale;
    }
}

/// Apply a causal mask to a flat row-major `rows x cols` score buffer.
///
/// Query row `i` is at absolute position `offset + i`; every key `j` with
/// `j > offset + i` is set to [`NEG_INF`]. Key positions before the offset are
/// always visible, so a KV-cached decode step with `offset > 0` can attend to
/// past tokens as well as the current one. Positions are never *unmasked* by
/// this call: a value already `-inf` stays `-inf`.
pub fn causal_mask_inplace(
    scores: &mut [f32],
    rows: usize,
    cols: usize,
    offset: usize,
) -> Result<()> {
    check_len(scores.len(), rows, cols)?;
    for i in 0..rows {
        // saturating: a silly offset must not wrap around into "see everything".
        let last_visible = offset.saturating_add(i).min(cols - 1);
        let row = &mut scores[i * cols..(i + 1) * cols];
        for value in row.iter_mut().skip(last_visible + 1) {
            *value = NEG_INF;
        }
    }
    Ok(())
}

/// Causal mask followed by a numerically stable row softmax.
///
/// This is the pair an attention kernel always wants together: mask first (so
/// masked positions are `-inf` before the max is taken) then normalise.
pub fn softmax_rows_causal_inplace(
    scores: &mut [f32],
    rows: usize,
    cols: usize,
    offset: usize,
) -> Result<()> {
    causal_mask_inplace(scores, rows, cols, offset)?;
    softmax_rows_inplace(scores, rows, cols)
}

/// Full attention-score normalisation: scale, causal mask, softmax.
///
/// `scale` is applied before masking, so a masked position cannot be revived by
/// a scaling step afterwards.
pub fn attention_softmax_inplace(
    scores: &mut [f32],
    rows: usize,
    cols: usize,
    offset: usize,
    scale: f32,
) -> Result<()> {
    check_len(scores.len(), rows, cols)?;
    if scale != 1.0 {
        scale_inplace(scores, scale);
    }
    softmax_rows_causal_inplace(scores, rows, cols, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in [-8, 8) (LCG, no external crates).
    fn lcg_values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / (1u64 << 24) as f32;
                unit * 16.0 - 8.0
            })
            .collect()
    }

    /// Straightforward f64 reference: subtract max, exp, divide.
    fn reference_softmax(row: &[f32]) -> Vec<f64> {
        let max = row
            .iter()
            .copied()
            .filter(|v| !v.is_infinite() || *v > 0.0)
            .fold(f64::NEG_INFINITY, |acc, v| acc.max(f64::from(v)));
        let exps: Vec<f64> = row
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .collect();
        let sum: f64 = exps.iter().sum();
        exps.iter().map(|e| e / sum).collect()
    }

    fn assert_close(actual: &[f32], expected: &[f64], atol: f64, context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: length");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let got = f64::from(*a);
            assert!(
                (got - e).abs() <= atol,
                "{context}: index {i} got {got}, expected {e} (atol {atol})"
            );
        }
    }

    #[test]
    fn uniform_logits_give_uniform_probabilities() {
        let mut row = vec![3.5f32; 8];
        softmax_inplace(&mut row).unwrap();
        for p in &row {
            assert!((p - 0.125).abs() < 1e-7, "expected 1/8, got {p}");
        }
    }

    #[test]
    fn known_two_way_split_is_exact() {
        // [0, ln 2] -> [1/3, 2/3]
        let mut row = vec![0.0f32, std::f32::consts::LN_2];
        softmax_inplace(&mut row).unwrap();
        assert!((row[0] - 1.0 / 3.0).abs() < 1e-6);
        assert!((row[1] - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn matches_f64_reference_on_random_rows() {
        for (n, seed) in [(1usize, 7u64), (5, 11), (64, 13), (257, 17)] {
            let input = lcg_values(n, seed);
            let got = softmax(&input).unwrap();
            let want = reference_softmax(&input);
            assert_close(&got, &want, 1e-6, &format!("random row n={n}"));
        }
    }

    #[test]
    fn matches_f64_reference_on_gnarly_magnitudes() {
        // Values far outside exp's safe input range, plus deep negatives.
        let input = vec![1.0e30f32, 1.0e30 - 1.0, -1.0e30, 0.0, 88.0, 87.0];
        let got = softmax(&input).unwrap();
        let want = reference_softmax(&input);
        assert_close(&got, &want, 1e-6, "gnarly magnitudes");
    }

    #[test]
    fn extreme_logits_never_produce_nan_or_inf() {
        let mut row = vec![f32::MAX, -f32::MAX, 1.0e-38, -1.0e-38, 0.0, f32::MIN];
        softmax_inplace(&mut row).unwrap();
        for (i, p) in row.iter().enumerate() {
            assert!(p.is_finite(), "index {i} is not finite: {p}");
            assert!(*p >= 0.0 && *p <= 1.0, "index {i} out of [0,1]: {p}");
        }
        let sum: f64 = row.iter().map(|v| f64::from(*v)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum was {sum}");
    }

    #[test]
    fn plus_infinity_takes_all_mass_and_is_shared() {
        let mut row = vec![0.0f32, f32::INFINITY, 5.0, f32::INFINITY];
        softmax_inplace(&mut row).unwrap();
        assert_eq!(row[0], 0.0);
        assert_eq!(row[2], 0.0);
        assert_eq!(row[1], 0.5);
        assert_eq!(row[3], 0.5);
        assert!(row.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fully_masked_row_is_zeros_not_nan() {
        let mut row = vec![NEG_INF; 6];
        softmax_inplace(&mut row).unwrap();
        assert_eq!(row, vec![0.0f32; 6]);
        assert!(row.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn nan_input_is_rejected_with_index() {
        let mut row = vec![1.0f32, f32::NAN, 2.0];
        match softmax_inplace(&mut row) {
            Err(SoftmaxError::NanInput { index, bits }) => {
                assert_eq!(index, 1);
                assert_eq!(bits, f32::NAN.to_bits());
            }
            other => panic!("expected NanInput, got {other:?}"),
        }
    }

    #[test]
    fn shift_invariance_holds() {
        let base = lcg_values(32, 23);
        let shifted: Vec<f32> = base.iter().map(|v| v + 120.0).collect();
        let a = softmax(&base).unwrap();
        let b = softmax(&shifted).unwrap();
        assert_close(&b, &a.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(), 1e-6,
                     "shift invariance");
    }

    #[test]
    fn softmax_is_deterministic_bit_for_bit() {
        let input = lcg_values(129, 29);
        let once = softmax(&input).unwrap();
        let twice = softmax(&input).unwrap();
        for (i, (a, b)) in once.iter().zip(twice.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "index {i} differed between runs");
        }
    }

    #[test]
    fn empty_row_is_a_noop() {
        let mut row: Vec<f32> = Vec::new();
        softmax_inplace(&mut row).unwrap();
        assert!(row.is_empty());
    }

    #[test]
    fn causal_mask_hides_future_positions_only() {
        let (rows, cols) = (4usize, 4usize);
        let mut scores = vec![1.0f32; rows * cols];
        causal_mask_inplace(&mut scores, rows, cols, 0).unwrap();
        for i in 0..rows {
            for j in 0..cols {
                let got = scores[i * cols + j];
                if j > i {
                    assert_eq!(got, NEG_INF, "row {i} col {j} should be masked");
                } else {
                    assert_eq!(got, 1.0, "row {i} col {j} should be visible");
                }
            }
        }
    }

    #[test]
    fn causal_mask_with_offset_matches_kv_cache_decode() {
        // Two decode steps after a 3-token prompt: absolute positions 3 and 4.
        let (rows, cols, offset) = (2usize, 5usize, 3usize);
        let mut scores = vec![0.0f32; rows * cols];
        causal_mask_inplace(&mut scores, rows, cols, offset).unwrap();
        for j in 0..=3 {
            assert_eq!(scores[j], 0.0, "past/current key {j} must be visible");
        }
        assert_eq!(scores[4], NEG_INF, "future key 4 must be hidden");
        // Second row is at position 4: everything visible.
        for j in 0..cols {
            assert_eq!(scores[cols + j], 0.0, "row 1 key {j} must be visible");
        }
    }

    #[test]
    fn causal_mask_never_unmasks_an_existing_minus_infinity() {
        let mut scores = vec![NEG_INF; 3];
        causal_mask_inplace(&mut scores, 1, 3, 0).unwrap();
        assert_eq!(scores, vec![NEG_INF, NEG_INF, NEG_INF]);
    }

    #[test]
    fn causal_softmax_row_sums_are_one_per_query() {
        let (rows, cols) = (5usize, 5usize);
        let mut scores = lcg_values(rows * cols, 31);
        let masked = scores.clone();
        softmax_rows_causal_inplace(&mut scores, rows, cols, 0).unwrap();

        for i in 0..rows {
            let row = &scores[i * cols..(i + 1) * cols];
            for j in 0..cols {
                if j > i {
                    assert_eq!(row[j], 0.0, "masked position must carry zero mass");
                }
            }
            let sum: f64 = row.iter().map(|v| f64::from(*v)).sum();
            assert!((sum - 1.0).abs() < 1e-6, "row {i} sums to {sum}");

            // Cross-check against masking the input and using the reference.
            let mut expected_input = masked[i * cols..(i + 1) * cols].to_vec();
            for value in expected_input.iter_mut().skip(i + 1) {
                *value = NEG_INF;
            }
            let want = reference_softmax(&expected_input);
            assert_close(row, &want, 1e-6, &format!("causal row {i}"));
        }
    }

    #[test]
    fn batched_softmax_leaves_later_rows_unaffected_by_earlier_ones() {
        let (rows, cols) = (3usize, 4usize);
        let mut batched = vec![0.0f32; rows * cols];
        batched[..cols].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        batched[cols..2 * cols].copy_from_slice(&[NEG_INF; 4]);
        batched[2 * cols..].copy_from_slice(&[-4.0, -3.0, -2.0, -1.0]);
        softmax_rows_inplace(&mut batched, rows, cols).unwrap();

        let first = softmax(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(&batched[..cols], &first[..]);
        assert_eq!(&batched[cols..2 * cols], &[0.0f32; 4]);
        let last = softmax(&[-4.0f32, -3.0, -2.0, -1.0]).unwrap();
        assert_eq!(&batched[2 * cols..], &last[..]);
    }

    #[test]
    fn attention_softmax_scales_before_masking() {
        let (rows, cols) = (2usize, 4usize);
        let mut scores = vec![2.0f32; rows * cols];
        attention_softmax_inplace(&mut scores, rows, cols, 0, 0.5).unwrap();

        // Row 0 can only see key 0, so it must put all of its mass there; row 1
        // sees two equal keys and splits evenly. Scaling happens first, so the
        // masked columns are 0.0 rather than a revived fraction.
        assert_eq!(&scores[..rows * cols], &[
            1.0, 0.0, 0.0, 0.0,
            0.5, 0.5, 0.0, 0.0,
        ]);
    }

    #[test]
    fn shape_errors_are_errors_not_panics() {
        let mut scores = vec![1.0f32; 6];
        assert!(matches!(
            softmax_rows_inplace(&mut scores, 2, 4),
            Err(SoftmaxError::LengthMismatch { expected: 8, actual: 6 })
        ));
        assert!(matches!(
            softmax_rows_inplace(&mut scores, 6, 0),
            Err(SoftmaxError::ZeroColumns)
        ));
        assert!(matches!(
            causal_mask_inplace(&mut scores, usize::MAX, 2, 0),
            Err(SoftmaxError::SizeOverflow { .. })
        ));
        // The message is user-facing, so it must name the real numbers.
        let msg = SoftmaxError::LengthMismatch { expected: 8, actual: 6 }.to_string();
        assert!(msg.contains('8') && msg.contains('6'), "unhelpful: {msg}");
    }

    #[test]
    fn long_row_stays_normalised() {
        let mut row = lcg_values(4096, 37);
        softmax_inplace(&mut row).unwrap();
        let sum: f64 = row.iter().map(|v| f64::from(*v)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum was {sum}");
        assert!(row.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn ticket_token_smoke() {
        // Executable proof for the ticket's acceptance criterion: extreme logits
        // through the kernel produce finite, normalised probabilities.
        let mut scores = vec![1.0e38f32, -1.0e38, 0.0, -0.0, 1.0e38];
        softmax_inplace(&mut scores).unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
        println!("ATLAS_107_OK softmax={scores:?}");
    }
}
