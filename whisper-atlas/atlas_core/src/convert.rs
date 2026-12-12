//! ATLAS-071: deterministic BF16 / F16 <-> F32 conversion.
//!
//! Model weights arrive as `f16` (IEEE binary16) or `bf16` (the top half of an
//! `f32`), and every kernel here computes in `f32`. The conversion between them
//! must be **deterministic** - the same 16 bits must always produce the same
//! `f32`, and rounding must not depend on a compiler, a CPU feature, or the
//! order of a loop - because a single differing ULP changes a generated token
//! and makes a golden-logit fixture untrustworthy.
//!
//! So nothing in this module uses `as f16`, table lookups built at runtime, or
//! platform intrinsics. Every value is derived from the bit pattern with integer
//! arithmetic:
//!
//! * **Up-conversion is exact** (`f16_to_f32`, `bf16_to_f32`). Every finite
//!   `f16` and every `bf16` is exactly representable in `f32`, so widening must
//!   never round. The tests prove this exhaustively over all 65,536 patterns of
//!   each format rather than on a sample.
//! * **Down-conversion rounds to nearest, ties to even** (`f32_to_f16`,
//!   `f32_to_bf16`), matching IEEE 754 default rounding and what PyTorch/numpy
//!   do. Subnormals, signed zeros, overflow to infinity and NaN quieting are all
//!   handled explicitly instead of falling out of undefined casts.
//!
//! That gives the round-trip guarantee the fixtures rely on:
//! `f32_to_f16(f16_to_f32(bits)) == bits` for every non-NaN pattern, and
//! `f32_to_bf16(bf16_to_f32(bits)) == bits` likewise.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConvertError {
    /// Destination and source slices hold a different number of elements.
    LengthMismatch { which: &'static str, expected: usize, actual: usize },
    /// A little-endian `f16`/`bf16` byte buffer must hold a whole number of u16s.
    OddByteLength { which: &'static str, actual: usize },
}

impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConvertError::LengthMismatch { which, expected, actual } => {
                write!(f, "{which} slice has {actual} elements, expected {expected}")
            }
            ConvertError::OddByteLength { which, actual } => {
                write!(f, "{which} byte buffer has {actual} bytes, not a whole number of u16s")
            }
        }
    }
}

impl std::error::Error for ConvertError {}

pub type Result<T> = std::result::Result<T, ConvertError>;

/// Exact `2^exp` as an `f64` for every exponent a 24-bit integer times this
/// value could need. Powers of two are exact in binary floating point, so this
/// never introduces error into the integer path below.
fn exp2_f64(exp: i32) -> f64 {
    debug_assert!((-1074..=1023).contains(&exp), "exponent {exp} out of f64 range");
    // Build the power from its mantissa/exponent field instead of `powi`, whose
    // accuracy is documented as approximate for negative exponents.
    if exp >= -1022 && exp <= 1023 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        // Only reachable for sub-normal-scale results; `2^exp` is then exactly
        // representable as half of the next power, so halve twice.
        let base = f64::from_bits(((-1022 + 1023) as u64) << 52);
        base * exp2_f64(exp + 1) / 2.0
    }
}

fn bit_length(value: u64) -> u32 {
    64 - value.leading_zeros()
}

/// Round `value` right by `shift` bits, nearest with ties to even.
fn round_shift_u64(value: u64, shift: u32) -> u64 {
    if shift == 0 {
        return value;
    }
    let base = value >> shift;
    let remainder = value & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if remainder > half {
        base + 1
    } else if remainder < half {
        base
    } else {
        // Exact tie: pick the neighbour with an even last bit.
        base + (base & 1)
    }
}

// ---------------------------------------------------------------------------
// Widening: exact, one direction only.
// ---------------------------------------------------------------------------

/// IEEE binary16 -> `f32`, exact. Subnormals, +-0, +-inf and NaN are preserved.
pub fn f16_to_f32(bits: u16) -> f32 {
    let negative = (bits >> 15) & 1 == 1;
    let exponent = ((bits >> 10) & 0x1F) as i32;
    let mantissa = (bits & 0x03FF) as u32;

    let magnitude = match exponent {
        0 => {
            // Zero, or mantissa * 2^-24. `mantissa` fits in 10 bits, so the
            // product is exact: scaling by a power of two cannot round.
            if mantissa == 0 {
                0.0f32
            } else {
                mantissa as f32 * exp2_f64(-24) as f32
            }
        }
        0x1F => {
            if mantissa == 0 {
                f32::INFINITY
            } else {
                // Quiet NaN: preserve the payload, force the quiet bit.
                let payload = (mantissa << 13) | 0x0040_0000;
                return f32::from_bits((negative as u32) << 31 | 0x7F80_0000 | payload);
            }
        }
        _ => {
            // (1024 + mantissa) * 2^(exponent - 25); the significand has at
            // most 11 significant bits, so both factors are exact.
            let significand = (1024 + mantissa) as f32;
            significand * exp2_f64(exponent - 25) as f32
        }
    };

    if negative { -magnitude } else { magnitude }
}

/// bfloat16 -> `f32`, exact: a `bf16` *is* the top 16 bits of an `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

// ---------------------------------------------------------------------------
// Narrowing: round to nearest, ties to even.
// ---------------------------------------------------------------------------

/// `f32` -> IEEE binary16 with round-to-nearest-ties-to-even.
///
/// Values that round beyond 65504 become `+-inf` (as IEEE 754 requires), values
/// below 2^-24 round to a subnormal or to signed zero, and NaN stays NaN.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;

    if exponent == 0xFF {
        return if mantissa == 0 {
            sign | 0x7C00
        } else {
            let mut payload = (mantissa >> 13) as u16;
            if payload == 0 {
                payload = 1;
            }
            sign | 0x7C00 | 0x0200 | payload
        };
    }

    let magnitude = f64::from(value.abs());
    if magnitude == 0.0 {
        return sign; // signed zero survives untouched
    }
    if magnitude >= 65536.0 {
        return sign | 0x7C00; // far above the largest binary16, no rounding needed
    }

    // value = m * 2^e with m a whole 24-bit significand (implicit bit included
    // for normals, bare mantissa for f32 subnormals).
    let m: u64 = if exponent == 0 {
        u64::from(mantissa)
    } else {
        u64::from(mantissa | 0x0080_0000)
    };
    let e: i32 = if exponent == 0 { -149 } else { exponent - 150 };

    // Express the value in binary16 subnormal units (2^-24). `q` is an exact
    // integer in f64 because |value| < 2^16 keeps q below 2^40.
    let q = (m as f64 * exp2_f64(e + 24)).round_ties_even() as u64;
    if q == 0 {
        return sign; // rounds to signed zero
    }
    if q < 1024 {
        return sign | q as u16; // binary16 subnormal: exponent field 0
    }

    // Normalise to an 11-bit significand, then split off the 10 stored bits.
    let mut shift = bit_length(q) - 11;
    let mut significand = round_shift_u64(q, shift);
    if significand == 2048 {
        // Rounding carried out of the significand: next binade, same value.
        significand = 1024;
        shift += 1;
    }
    let half_exponent = shift as i32 + 1;
    if half_exponent >= 31 {
        return sign | 0x7C00; // overflow to infinity
    }
    sign | ((half_exponent as u16) << 10) | (significand as u16 - 1024)
}

/// `f32` -> bfloat16 with round-to-nearest-ties-to-even on the dropped 16 bits.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let is_nan = (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0;
    if is_nan {
        // Keep the sign, keep a non-zero payload, force the quiet bit.
        let payload = (bits >> 16) & 0x007F;
        let payload = if payload == 0 { 1 } else { payload };
        return (((bits >> 16) & 0x8000) as u16) | 0x7F80 | 0x0040 | payload as u16;
    }

    let low = bits & 0xFFFF;
    let lsb = (bits >> 16) & 1;
    let truncated = (bits >> 16) as u16;
    if low > 0x8000 || (low == 0x8000 && lsb == 1) {
        // Carry propagates into the exponent, which is exactly what makes
        // values just below a binade round up into the next one (or to inf).
        truncated.wrapping_add(1)
    } else {
        truncated
    }
}

// ---------------------------------------------------------------------------
// Slice / byte-buffer helpers used by the safetensors and GGUF loaders.
// ---------------------------------------------------------------------------

fn check_len(which: &'static str, src: usize, dst: usize) -> Result<()> {
    if src != dst {
        return Err(ConvertError::LengthMismatch { which, expected: src, actual: dst });
    }
    Ok(())
}

/// Widen a whole `f16` buffer into `f32`.
pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) -> Result<()> {
    check_len("f16", src.len(), dst.len())?;
    for (out, &bits) in dst.iter_mut().zip(src.iter()) {
        *out = f16_to_f32(bits);
    }
    Ok(())
}

/// Widen a whole `bf16` buffer into `f32`.
pub fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) -> Result<()> {
    check_len("bf16", src.len(), dst.len())?;
    for (out, &bits) in dst.iter_mut().zip(src.iter()) {
        *out = bf16_to_f32(bits);
    }
    Ok(())
}

/// Narrow a whole `f32` buffer into `f16`.
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) -> Result<()> {
    check_len("f32", src.len(), dst.len())?;
    for (out, &value) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_f16(value);
    }
    Ok(())
}

/// Narrow a whole `f32` buffer into `bf16`.
pub fn f32_to_bf16_slice(src: &[f32], dst: &mut [u16]) -> Result<()> {
    check_len("f32", src.len(), dst.len())?;
    for (out, &value) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_bf16(value);
    }
    Ok(())
}

/// Decode a little-endian `f16` byte buffer (the on-disk safetensors layout)
/// straight into `f32`. Odd byte counts are an error, never a silent truncation.
pub fn f16_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) -> Result<()> {
    if src.len() % 2 != 0 {
        return Err(ConvertError::OddByteLength { which: "f16", actual: src.len() });
    }
    check_len("f16", src.len() / 2, dst.len())?;
    for (i, out) in dst.iter_mut().enumerate() {
        *out = f16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
    }
    Ok(())
}

/// Decode a little-endian `bf16` byte buffer into `f32`.
pub fn bf16_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) -> Result<()> {
    if src.len() % 2 != 0 {
        return Err(ConvertError::OddByteLength { which: "bf16", actual: src.len() });
    }
    check_len("bf16", src.len() / 2, dst.len())?;
    for (i, out) in dst.iter_mut().enumerate() {
        *out = bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent f64 reference for a binary16 pattern: value = scale * 2^exponent.
    fn reference_f16(bits: u16) -> Option<f64> {
        let negative = (bits >> 15) & 1 == 1;
        let exponent = ((bits >> 10) & 0x1F) as i32;
        let mantissa = i64::from(bits & 0x03FF);
        let value = if exponent == 0 {
            mantissa as f64 * exp2_f64(-24)
        } else if exponent == 0x1F {
            return None; // inf / nan handled separately
        } else {
            (1024 + mantissa) as f64 * exp2_f64(exponent - 25)
        };
        Some(if negative { -value } else { value })
    }

    fn reference_bf16(bits: u16) -> Option<f64> {
        let negative = (bits >> 15) & 1 == 1;
        let exponent = ((bits >> 7) & 0xFF) as i32;
        let mantissa = i64::from(bits & 0x007F);
        let value = if exponent == 0 {
            mantissa as f64 * exp2_f64(-133)
        } else if exponent == 0xFF {
            return None;
        } else {
            // (128 + mantissa) * 2^(exponent - 134)
            (128 + mantissa) as f64 * exp2_f64(exponent - 134)
        };
        Some(if negative { -value } else { value })
    }

    #[test]
    fn known_binary16_values_are_exact() {
        let cases: &[(u16, f32)] = &[
            (0x0000, 0.0),
            (0x8000, -0.0),
            (0x0001, 5.960_464_5e-8), // smallest subnormal, 2^-24
            (0x03FF, 6.097_555e-5),   // largest subnormal
            (0x0400, 6.103_515_6e-5), // smallest normal, 2^-14
            (0x3555, 0.333_251_95),   // inexact decimal, exact binary value
            (0x3C00, 1.0),
            (0x3C01, 1.000_976_6),
            (0x4000, 2.0),
            (0x7BFF, 65504.0), // largest finite
            (0x7C00, f32::INFINITY),
            (0xFC00, f32::NEG_INFINITY),
        ];
        for &(bits, want) in cases {
            let got = f16_to_f32(bits);
            assert_eq!(got, want, "f16 {bits:#06x}");
            assert_eq!(got.to_bits(), want.to_bits(), "bits differ for {bits:#06x}");
        }
    }

    #[test]
    fn known_bfloat16_values_are_exact() {
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert_eq!(bf16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
        assert_eq!(bf16_to_f32(0x4000), 2.0);
        assert_eq!(bf16_to_f32(0x4049), 3.140625); // 0x4049 << 16
        assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
        assert_eq!(bf16_to_f32(0x0001), 9.183_55e-41); // smallest bf16 subnormal
        assert!(bf16_to_f32(0x7FC0).is_nan());
    }

    #[test]
    fn every_binary16_pattern_widens_exactly_and_round_trips() {
        for bits in 0u32..=0xFFFF {
            let bits = bits as u16;
            let width = f16_to_f32(bits);
            let is_nan = (bits >> 10) & 0x1F == 0x1F && bits & 0x03FF != 0;
            if is_nan {
                assert!(width.is_nan(), "f16 NaN {bits:#06x} became {width}");
                continue;
            }
            match reference_f16(bits) {
                Some(want) => {
                    assert!(width.is_finite() || width.is_infinite());
                    assert_eq!(f64::from(width), want, "f16 {bits:#06x} widened to {width}");
                }
                None => assert!(width.is_infinite(), "f16 inf {bits:#06x} became {width}"),
            }
            assert_eq!(f32_to_f16(width), bits, "round trip lost {bits:#06x}");
        }
    }

    #[test]
    fn every_bfloat16_pattern_widens_exactly_and_round_trips() {
        for bits in 0u32..=0xFFFF {
            let bits = bits as u16;
            let width = bf16_to_f32(bits);
            let is_nan = bits & 0x7F80 == 0x7F80 && bits & 0x007F != 0;
            if is_nan {
                assert!(width.is_nan(), "bf16 NaN {bits:#06x} became {width}");
                continue;
            }
            match reference_bf16(bits) {
                Some(want) => assert_eq!(
                    f64::from(width),
                    want,
                    "bf16 {bits:#06x} widened to {width}"
                ),
                None => assert!(width.is_infinite()),
            }
            assert_eq!(f32_to_bf16(width), bits, "round trip lost {bits:#06x}");
        }
    }

    #[test]
    fn narrowing_rounds_ties_to_even() {
        // Neighbouring binary16 values around 1.0: 1.0 (0x3C00) and
        // 1 + 2^-10 (0x3C01).
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11) - 2f32.powi(-24)), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11) + 2f32.powi(-23)), 0x3C01);
        // Exact midpoint between 0x3C00 and 0x3C01: even neighbour wins.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3C00);
        // Exact midpoint between 0x3C01 and 0x3C02: even neighbour wins.
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        // Same rule in bf16 (halfway between 1.0 and 1.0078125).
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
    }

    #[test]
    fn narrowing_handles_subnormals_zero_and_saturation() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        // 2^-25 is exactly half the smallest subnormal: ties to even -> zero.
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000);
        // 1.5 subnormal units is an exact tie between 0x0001 and 0x0002;
        // ties to even therefore picks 0x0002.
        assert_eq!(f32_to_f16(1.5 * 2f32.powi(-24)), 0x0002);
        assert_eq!(f32_to_f16(1.4 * 2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16(2f32.powi(-24)), 0x0001);
        // Rounding up inside the subnormal range still reaches the first normal.
        assert_eq!(f32_to_f16(1023.5 * 2f32.powi(-24)), 0x0400);
        // Largest finite binary16 stays finite; above the tie it saturates.
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65504.0 + 8.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00); // tie rounds up to infinity
        assert_eq!(f32_to_f16(1.0e10), 0x7C00);
        assert_eq!(f32_to_f16(-1.0e10), 0xFC00);
        assert_eq!(f32_to_f16(-65504.0), 0xFBFF);
    }

    #[test]
    fn infinities_and_nan_are_preserved() {
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert!(f32_to_bf16(f32::NAN) & 0x7F80 == 0x7F80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        // A NaN must never narrow into an infinity: that would turn "unknown"
        // into "saturated", which downstream kernels treat very differently.
        for payload in [1u32, 2, 0x40_0000, 0x7F_FFFF] {
            let nan = f32::from_bits(0x7F80_0000 | payload);
            // A NaN keeps an all-ones exponent but must keep a non-zero
            // significand - that is the difference between NaN and infinity.
            let half = f32_to_f16(nan);
            assert_eq!(half & 0x7C00, 0x7C00);
            assert_ne!(half & 0x03FF, 0, "payload {payload:#x} became inf");
            let brain = f32_to_bf16(nan);
            assert_eq!(brain & 0x7F80, 0x7F80);
            assert_ne!(brain & 0x007F, 0, "payload {payload:#x} became inf");
        }
    }

    #[test]
    fn narrowing_error_never_exceeds_half_an_ulp() {
        // Sweep a wide band of magnitudes; each result must be within half a
        // binary16 ulp of the input.
        let mut value = 1.0f32;
        while value < 60_000.0 {
            let narrow = f16_to_f32(f32_to_f16(value));
            let ulp = f16_ulp(value);
            let diff = (f64::from(narrow) - f64::from(value)).abs();
            assert!(
                diff <= ulp / 2.0 + f64::EPSILON,
                "value {value} -> {narrow} differs by {diff}, half-ulp is {}",
                ulp / 2.0
            );
            value *= 1.37;
        }

        let mut small = 2f32.powi(-20);
        while small > 1e-8 {
            let narrow = f16_to_f32(f32_to_f16(small));
            let diff = (f64::from(narrow) - f64::from(small)).abs();
            assert!(diff <= 2f64.powi(-25), "value {small} -> {narrow} off by {diff}");
            small *= 0.71;
        }
    }

    /// Order key for a 16-bit float: negatives compare below positives even
    /// though they carry the high bit, so the raw bits are not monotonic.
    fn ordered_key(bits: u16) -> i32 {
        if bits & 0x8000 != 0 {
            -i32::from(bits & 0x7FFF)
        } else {
            i32::from(bits)
        }
    }

    /// Distance between the binary16 neighbours of `value`, in f64.
    fn f16_ulp(value: f32) -> f64 {
        let exponent = value.abs().log2().floor() as i32;
        exp2_f64(exponent - 10)
    }

    #[test]
    fn conversion_is_monotonic_and_deterministic() {
        let mut previous = ordered_key(f32_to_f16(-1000.0));
        let mut value = -1000.0f32;
        while value <= 1000.0 {
            let bits = f32_to_f16(value);
            let current = ordered_key(bits);
            assert!(current >= previous, "monotonicity broke at {value}");
            assert_eq!(bits, f32_to_f16(value), "non-deterministic at {value}");
            previous = current;
            value += 0.25;
        }
    }

    #[test]
    fn slice_helpers_convert_and_reject_bad_shapes() {
        let src = [0x3C00u16, 0x4000, 0xBC00];
        let mut dst = [0.0f32; 3];
        f16_to_f32_slice(&src, &mut dst).unwrap();
        assert_eq!(dst, [1.0, 2.0, -1.0]);

        let mut round_trip = [0u16; 3];
        f32_to_f16_slice(&dst, &mut round_trip).unwrap();
        assert_eq!(round_trip, src);

        let bf = [0x3F80u16, 0xC000];
        let mut wide = [0.0f32; 2];
        bf16_to_f32_slice(&bf, &mut wide).unwrap();
        assert_eq!(wide, [1.0, -2.0]);
        let mut back = [0u16; 2];
        f32_to_bf16_slice(&wide, &mut back).unwrap();
        assert_eq!(back, bf);

        let short: &mut [f32] = &mut [];
        assert!(matches!(
            f16_to_f32_slice(&src, short),
            Err(ConvertError::LengthMismatch { which: "f16", expected: 3, actual: 0 })
        ));
    }

    #[test]
    fn little_endian_bytes_decode_like_safetensors() {
        // 1.0 in binary16 is 0x3C00 -> little-endian bytes 0x00 0x3C.
        let bytes = [0x00u8, 0x3C, 0x00, 0x40];
        let mut out = [0.0f32; 2];
        f16_le_bytes_to_f32(&bytes, &mut out).unwrap();
        assert_eq!(out, [1.0, 2.0]);

        let bf_bytes = [0x80u8, 0x3F];
        let mut bf_out = [0.0f32; 1];
        bf16_le_bytes_to_f32(&bf_bytes, &mut bf_out).unwrap();
        assert_eq!(bf_out, [1.0]);

        assert!(matches!(
            f16_le_bytes_to_f32(&[0x00, 0x3C, 0x01], &mut [0.0f32; 1]),
            Err(ConvertError::OddByteLength { which: "f16", actual: 3 })
        ));
    }

    #[test]
    fn ticket_token_smoke() {
        // End-to-end proof for the ticket: widen, compute, narrow, widen again.
        let weights = [0x3C00u16, 0x3800, 0xC000, 0x7BFF, 0x0001];
        let mut wide = vec![0.0f32; weights.len()];
        f16_to_f32_slice(&weights, &mut wide).unwrap();
        let mut back = vec![0u16; wide.len()];
        f32_to_f16_slice(&wide, &mut back).unwrap();
        assert_eq!(back, weights);
        println!("ATLAS_071_OK f16={weights:?} f32={wide:?}");
    }
}
