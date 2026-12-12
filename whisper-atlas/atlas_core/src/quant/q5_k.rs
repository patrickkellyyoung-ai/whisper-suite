//! GGML **Q5_K** decoder (ATLAS-309): 256 weights in 176 bytes.
//!
//! ```text
//! struct block_q5_K {            // 176 bytes
//!     f16     d;                 //   0..2    super-block scale for the sub-block scales
//!     f16     dmin;              //   2..4    super-block scale for the sub-block mins
//!     uint8_t scales[12];        //   4..16   8 x (6-bit scale, 6-bit min), packed
//!     uint8_t qh[32];            //  16..48   5th (high) bit of every weight
//!     uint8_t qs[128];           //  48..176  low 4 bits, two weights per byte
//! };
//! ```
//!
//! The block is 8 sub-blocks of 32 weights. For chunk `c` in 0..4 (64 weights):
//! the first 32 weights are the LOW nibbles of `qs[32c .. 32c+32]` with their
//! 5th bit in `qh[l] & (1 << 2c)`, sub-block `2c`; the next 32 are the HIGH
//! nibbles of the same bytes with the 5th bit in `qh[l] & (1 << (2c+1))`,
//! sub-block `2c+1`. A weight decodes to
//!
//! ```text
//! y = d * sc[s] * q - dmin * m[s]          q in 0..=31, sc/m in 0..=63
//! ```
//!
//! The 12 scale bytes follow llama.cpp's `get_scale_min_k4`: sub-blocks 0..4
//! keep (scale, min) in the low 6 bits of bytes `0..4` / `4..8`; sub-blocks
//! 4..8 take their low 4 bits from bytes `8..12` (scale in the low nibble, min
//! in the high nibble) and their top 2 bits from the high 2 bits of bytes
//! `0..4` (scale) and `4..8` (min).
//!
//! Floating point is evaluated as `d1 * q - m1` with `d1 = d * sc` and
//! `m1 = dmin * m`, exactly as the reference does, so results are bit-identical.

use crate::ops::embed::f16_bits_to_f32;

/// Weights per block (`QK_K`).
pub const QK_K: usize = 256;
/// Bytes per Q5_K block.
pub const BLOCK_BYTES: usize = 176;

const SCALES_OFF: usize = 4;
const QH_OFF: usize = 16;
const QS_OFF: usize = 48;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q5KError {
    /// A block slice was not exactly 176 bytes.
    BadBlockLen { actual: usize },
    /// Byte length is not a whole number of 176-byte blocks.
    TruncatedBlocks { actual: usize },
    /// Element count is not a multiple of 256.
    NotBlockAligned { n: usize },
    /// Provided bytes do not match the requested element count.
    LengthMismatch { expected_bytes: usize, actual_bytes: usize },
    /// Output slice length does not match the number of decoded elements.
    OutputLenMismatch { expected: usize, actual: usize },
}

impl core::fmt::Display for Q5KError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadBlockLen { actual } => write!(f, "Q5_K block must be {BLOCK_BYTES} bytes, got {actual}"),
            Self::TruncatedBlocks { actual } => {
                write!(f, "{actual} bytes is not a whole number of {BLOCK_BYTES}-byte Q5_K blocks")
            }
            Self::NotBlockAligned { n } => write!(f, "{n} elements is not a multiple of {QK_K}"),
            Self::LengthMismatch { expected_bytes, actual_bytes } => {
                write!(f, "Q5_K data is {actual_bytes} bytes, expected {expected_bytes}")
            }
            Self::OutputLenMismatch { expected, actual } => {
                write!(f, "output has {actual} slots, expected {expected}")
            }
        }
    }
}

impl std::error::Error for Q5KError {}

/// Unpack the 12 scale bytes into 8 six-bit scales and 8 six-bit mins
/// (llama.cpp `get_scale_min_k4`).
pub fn unpack_scales_mins(q: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..8 {
        if j < 4 {
            sc[j] = q[j] & 63;
            mn[j] = q[j + 4] & 63;
        } else {
            sc[j] = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
            mn[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
    (sc, mn)
}

/// Decode one 176-byte block into 256 f32 weights.
pub fn dequantize_block(block: &[u8], out: &mut [f32; QK_K]) -> Result<(), Q5KError> {
    if block.len() != BLOCK_BYTES {
        return Err(Q5KError::BadBlockLen { actual: block.len() });
    }
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut packed = [0u8; 12];
    packed.copy_from_slice(&block[SCALES_OFF..SCALES_OFF + 12]);
    let (sc, mn) = unpack_scales_mins(&packed);
    let qh = &block[QH_OFF..QH_OFF + 32];
    let qs = &block[QS_OFF..QS_OFF + 128];

    for c in 0..4 {
        let (s_lo, s_hi) = (2 * c, 2 * c + 1);
        let d1 = d * f32::from(sc[s_lo]);
        let m1 = dmin * f32::from(mn[s_lo]);
        let d2 = d * f32::from(sc[s_hi]);
        let m2 = dmin * f32::from(mn[s_hi]);
        let (u1, u2) = (1u8 << (2 * c), 2u8 << (2 * c));
        let ql = &qs[32 * c..32 * c + 32];
        for l in 0..32 {
            let lo = u32::from(ql[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi = u32::from(ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            out[64 * c + l] = d1 * lo as f32 - m1;
            out[64 * c + 32 + l] = d2 * hi as f32 - m2;
        }
    }
    Ok(())
}

/// Decode `data` (whole blocks) into `out` (`data.len() / 176 * 256` floats).
pub fn dequantize_into(data: &[u8], out: &mut [f32]) -> Result<(), Q5KError> {
    if data.len() % BLOCK_BYTES != 0 {
        return Err(Q5KError::TruncatedBlocks { actual: data.len() });
    }
    let expected = data.len() / BLOCK_BYTES * QK_K;
    if out.len() != expected {
        return Err(Q5KError::OutputLenMismatch { expected, actual: out.len() });
    }
    let mut tmp = [0f32; QK_K];
    for (block, dst) in data.chunks_exact(BLOCK_BYTES).zip(out.chunks_exact_mut(QK_K)) {
        dequantize_block(block, &mut tmp)?;
        dst.copy_from_slice(&tmp);
    }
    Ok(())
}

/// Decode a row of `n` elements (`n` a multiple of 256) from exactly `n/256`
/// blocks into a new vector.
pub fn dequantize_row(data: &[u8], n: usize) -> Result<Vec<f32>, Q5KError> {
    if n % QK_K != 0 {
        return Err(Q5KError::NotBlockAligned { n });
    }
    let expected_bytes = n / QK_K * BLOCK_BYTES;
    if data.len() != expected_bytes {
        return Err(Q5KError::LengthMismatch { expected_bytes, actual_bytes: data.len() });
    }
    let mut out = vec![0f32; n];
    dequantize_into(data, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::quant_q4::f32_to_f16_bits;
    use crate::quant::dtypes;

    // ---------------- independent encoder (the inverse of the layout) -------------
    fn pack_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            q[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
            q[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
        }
        q
    }

    /// Build a block from d, dmin, per-sub-block scales/mins and 256 five-bit values.
    fn encode(d: f32, dmin: f32, sc: &[u8; 8], mn: &[u8; 8], q: &[u8; QK_K]) -> Vec<u8> {
        let mut b = Vec::with_capacity(BLOCK_BYTES);
        b.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        b.extend_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
        b.extend_from_slice(&pack_scales(sc, mn));
        let mut qh = [0u8; 32];
        let mut ql = [0u8; 128];
        for c in 0..4 {
            for l in 0..32 {
                let lo = q[64 * c + l];
                let hi = q[64 * c + 32 + l];
                assert!(lo < 32 && hi < 32);
                ql[32 * c + l] = (lo & 15) | ((hi & 15) << 4);
                qh[l] |= ((lo >> 4) & 1) << (2 * c);
                qh[l] |= ((hi >> 4) & 1) << (2 * c + 1);
            }
        }
        b.extend_from_slice(&qh);
        b.extend_from_slice(&ql);
        assert_eq!(b.len(), BLOCK_BYTES);
        b
    }

    /// Analytic value of weight `i` straight from the formula.
    fn analytic(d: f32, dmin: f32, sc: &[u8; 8], mn: &[u8; 8], q: &[u8; QK_K], i: usize) -> f64 {
        let s = i / 32; // sub-block index 0..8
        f64::from(d) * f64::from(sc[s]) * f64::from(q[i]) - f64::from(dmin) * f64::from(mn[s])
    }

    // ---------------- literal transliteration of llama.cpp dequantize_row_q5_K ----
    fn get_scale_min_k4(j: usize, q: &[u8], d: &mut u8, m: &mut u8) {
        if j < 4 {
            *d = q[j] & 63;
            *m = q[j + 4] & 63;
        } else {
            *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }

    fn reference_decode(block: &[u8]) -> Vec<f32> {
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let min = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qh = &block[16..48];
        let mut ql = &block[48..176];
        let mut y = Vec::new();
        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        let (mut sc, mut m) = (0u8, 0u8);
        let mut j = 0;
        while j < QK_K {
            get_scale_min_k4(is, scales, &mut sc, &mut m);
            let d1 = d * f32::from(sc);
            let m1 = min * f32::from(m);
            get_scale_min_k4(is + 1, scales, &mut sc, &mut m);
            let d2 = d * f32::from(sc);
            let m2 = min * f32::from(m);
            for l in 0..32 {
                y.push(d1 * f32::from((ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) - m1);
            }
            for l in 0..32 {
                y.push(d2 * f32::from((ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) - m2);
            }
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
            j += 64;
        }
        y
    }

    // ---------------- helpers ----------------
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    fn decode(block: &[u8]) -> [f32; QK_K] {
        let mut out = [0f32; QK_K];
        dequantize_block(block, &mut out).unwrap();
        out
    }

    // ---------------- tests ----------------
    #[test]
    fn stride_matches_dtype_table() {
        let t = dtypes::by_name("Q5_K").unwrap();
        assert_eq!((t.block_size as usize, t.type_size as usize), (QK_K, BLOCK_BYTES));
        assert_eq!(2 + 2 + 12 + 32 + 128, BLOCK_BYTES);
    }

    #[test]
    fn scale_pack_unpack_roundtrip_exhaustive_per_slot() {
        // Every (value) in every one of the 16 slots, others random.
        let mut rng = Lcg(5);
        for slot in 0..16 {
            for v in 0..64u8 {
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for i in 0..8 {
                    sc[i] = (rng.next() % 64) as u8;
                    mn[i] = (rng.next() % 64) as u8;
                }
                if slot < 8 { sc[slot] = v } else { mn[slot - 8] = v }
                let (sc2, mn2) = unpack_scales_mins(&pack_scales(&sc, &mn));
                assert_eq!((sc, mn), (sc2, mn2), "slot {slot} value {v}");
            }
        }
    }

    #[test]
    fn unpack_matches_literal_reference_on_random_bytes() {
        let mut rng = Lcg(77);
        for _ in 0..20000 {
            let mut q = [0u8; 12];
            for b in q.iter_mut() {
                *b = rng.next() as u8;
            }
            let (sc, mn) = unpack_scales_mins(&q);
            for j in 0..8 {
                let (mut d, mut m) = (0u8, 0u8);
                get_scale_min_k4(j, &q, &mut d, &mut m);
                assert_eq!((sc[j], mn[j]), (d, m));
                assert!(sc[j] < 64 && mn[j] < 64);
            }
        }
    }

    #[test]
    fn known_vector_matches_hand_arithmetic() {
        // d=0.5, dmin=0.25, sc=[1,2,3,4,5,6,7,8], mn=[8,7,6,5,4,3,2,1]
        let sc = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mn = [8u8, 7, 6, 5, 4, 3, 2, 1];
        let mut q = [0u8; QK_K];
        for (i, v) in q.iter_mut().enumerate() {
            *v = (i % 32) as u8; // 0..31 in every sub-block
        }
        let y = decode(&encode(0.5, 0.25, &sc, &mn, &q));
        // sub-block 0, weight 0: 0.5*1*0 - 0.25*8 = -2.0
        assert_eq!(y[0], -2.0);
        // sub-block 0, weight 31: 0.5*1*31 - 2 = 13.5
        assert_eq!(y[31], 13.5);
        // sub-block 7, weight 31 (index 255): 0.5*8*31 - 0.25*1 = 123.75
        assert_eq!(y[255], 123.75);
        // sub-block 4, weight 16 (index 144): 0.5*5*16 - 0.25*4 = 39.0
        assert_eq!(y[144], 39.0);
    }

    #[test]
    fn matches_analytic_formula_and_reference_on_random_blocks() {
        let mut rng = Lcg(2024);
        let halves = [0.0f32, 0.25, 0.5, 1.0, 2.0, 0.125, 3.0, 0.0078125];
        for iter in 0..3000 {
            let d = halves[(rng.next() % 8) as usize];
            let dmin = halves[(rng.next() % 8) as usize];
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for i in 0..8 {
                sc[i] = (rng.next() % 64) as u8;
                mn[i] = (rng.next() % 64) as u8;
            }
            let mut q = [0u8; QK_K];
            for v in q.iter_mut() {
                *v = (rng.next() % 32) as u8;
            }
            let block = encode(d, dmin, &sc, &mn, &q);
            let y = decode(&block);
            let r = reference_decode(&block);
            for i in 0..QK_K {
                assert_eq!(y[i].to_bits(), r[i].to_bits(), "iter {iter} idx {i}: ref");
                let a = analytic(d, dmin, &sc, &mn, &q, i);
                assert!((f64::from(y[i]) - a).abs() <= 1e-4 * a.abs().max(1.0), "iter {iter} idx {i}: {} vs {a}", y[i]);
            }
        }
    }

    #[test]
    fn decodes_arbitrary_random_bytes_identically_to_reference() {
        let mut rng = Lcg(31337);
        for _ in 0..3000 {
            let mut block = vec![0u8; BLOCK_BYTES];
            for b in block.iter_mut() {
                *b = rng.next() as u8;
            }
            // keep d/dmin finite so NaN != NaN cannot mask a difference
            block[1] &= 0x3F;
            block[3] &= 0x3F;
            let (y, r) = (decode(&block), reference_decode(&block));
            for i in 0..QK_K {
                assert_eq!(y[i].to_bits(), r[i].to_bits(), "idx {i}");
            }
        }
    }

    #[test]
    fn every_position_isolated_exposes_the_full_bit_layout() {
        // One weight = 31, all others 0, d=1, sc=1, dmin=0: output must be 31 at exactly that index.
        let sc = [1u8; 8];
        let mn = [0u8; 8];
        for p in 0..QK_K {
            let mut q = [0u8; QK_K];
            q[p] = 31;
            let y = decode(&encode(1.0, 0.0, &sc, &mn, &q));
            for i in 0..QK_K {
                assert_eq!(y[i], if i == p { 31.0 } else { 0.0 }, "p {p} i {i}");
            }
        }
        // And one weight with ONLY the high bit (16) to pin qh addressing.
        for p in 0..QK_K {
            let mut q = [0u8; QK_K];
            q[p] = 16;
            let y = decode(&encode(1.0, 0.0, &sc, &mn, &q));
            assert_eq!(y.iter().filter(|v| **v != 0.0).count(), 1, "p {p}");
            assert_eq!(y[p], 16.0, "p {p}");
        }
    }

    #[test]
    fn every_scale_and_min_slot_hits_exactly_its_sub_block() {
        let q = [1u8; QK_K];
        for s in 0..8 {
            for v in [1u8, 17, 33, 63] {
                let mut sc = [0u8; 8];
                sc[s] = v;
                let y = decode(&encode(1.0, 0.0, &sc, &[0u8; 8], &q));
                for i in 0..QK_K {
                    assert_eq!(y[i], if i / 32 == s { f32::from(v) } else { 0.0 }, "scale s{s} v{v} i{i}");
                }
                let mut mn = [0u8; 8];
                mn[s] = v;
                let y = decode(&encode(0.0, 1.0, &[0u8; 8], &mn, &q));
                for i in 0..QK_K {
                    assert_eq!(y[i], if i / 32 == s { -f32::from(v) } else { 0.0 }, "min s{s} v{v} i{i}");
                }
            }
        }
    }

    #[test]
    fn boundary_blocks() {
        // all-zero block -> all zeros
        assert!(decode(&vec![0u8; BLOCK_BYTES]).iter().all(|v| *v == 0.0));
        // minimum: q=0 everywhere, sc=0, m=63, dmin=2 -> -126
        let y = decode(&encode(0.0, 2.0, &[0; 8], &[63; 8], &[0; QK_K]));
        assert!(y.iter().all(|v| *v == -126.0));
        // maximum: q=31, sc=63, m=0, d=2 -> 2*63*31 = 3906
        let y = decode(&encode(2.0, 0.0, &[63; 8], &[0; 8], &[31; QK_K]));
        assert!(y.iter().all(|v| *v == 3906.0));
        // mixed extreme: q=31, sc=63, m=63, d=1, dmin=1 -> 1953 - 63 = 1890
        let y = decode(&encode(1.0, 1.0, &[63; 8], &[63; 8], &[31; QK_K]));
        assert!(y.iter().all(|v| *v == 1890.0));
        // negative d flips sign
        let y = decode(&encode(-1.0, 0.0, &[1; 8], &[0; 8], &[5; QK_K]));
        assert!(y.iter().all(|v| *v == -5.0));
        // inf scale does not panic and produces inf/NaN, never garbage-in-bounds
        let mut b = encode(1.0, 0.0, &[1; 8], &[0; 8], &[1; QK_K]);
        b[0] = 0x00;
        b[1] = 0x7C; // d = +inf
        let y = decode(&b);
        assert!(y.iter().all(|v| v.is_infinite() || v.is_nan()));
    }

    #[test]
    fn row_decode_multi_block_and_errors() {
        let mut rng = Lcg(9);
        let mut data = Vec::new();
        let mut want = Vec::new();
        for _ in 0..5 {
            let mut b = vec![0u8; BLOCK_BYTES];
            for x in b.iter_mut() {
                *x = rng.next() as u8;
            }
            b[1] &= 0x3F;
            b[3] &= 0x3F;
            want.extend(reference_decode(&b));
            data.extend(b);
        }
        let got = dequantize_row(&data, 5 * QK_K).unwrap();
        assert_eq!(got.len(), 1280);
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(dequantize_row(&[], 0).unwrap(), Vec::<f32>::new());

        assert_eq!(dequantize_row(&data, 255), Err(Q5KError::NotBlockAligned { n: 255 }));
        assert_eq!(
            dequantize_row(&data[..BLOCK_BYTES], 2 * QK_K),
            Err(Q5KError::LengthMismatch { expected_bytes: 352, actual_bytes: 176 })
        );
        assert_eq!(dequantize_row(&data[..175], 256), Err(Q5KError::LengthMismatch { expected_bytes: 176, actual_bytes: 175 }));
        let mut out = vec![0f32; 10];
        assert_eq!(dequantize_into(&data[..177], &mut out), Err(Q5KError::TruncatedBlocks { actual: 177 }));
        assert_eq!(
            dequantize_into(&data[..BLOCK_BYTES], &mut out),
            Err(Q5KError::OutputLenMismatch { expected: 256, actual: 10 })
        );
        let mut one = [0f32; QK_K];
        assert_eq!(dequantize_block(&data[..100], &mut one), Err(Q5KError::BadBlockLen { actual: 100 }));
    }
}
