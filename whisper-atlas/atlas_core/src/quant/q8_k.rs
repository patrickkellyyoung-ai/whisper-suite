//! On-the-fly f32 to GGML Q8_K (super-block of 256) with group bsums.
//!
//! Layout matches `block_q8_K`: scale `d`, 256 int8 quants, and 16 int16
//! sums of each group of 16 quants. Those sums are the integer side of a
//! Q8_K dot product.

pub const QK_K: usize = 256;
pub const GROUPS: usize = QK_K / 16;

/// One Q8_K super-block. 292 bytes, same field order as llama.cpp.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; GROUPS],
}

/// GGML `nearest_int`: round half toward even via the 2^23 mantissa trick.
pub fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0;
    let bits = val.to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// Quantize a row whose length is a multiple of 256.
pub fn quantize_f32_q8_k(row: &[f32]) -> Result<Vec<BlockQ8K>, String> {
    if row.is_empty() || row.len() % QK_K != 0 {
        return Err(format!(
            "Q8_K length {} is not a positive multiple of {QK_K}",
            row.len()
        ));
    }
    let mut blocks = Vec::with_capacity(row.len() / QK_K);
    for chunk in row.chunks_exact(QK_K) {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let mut qs = [0i8; QK_K];
        let mut bsums = [0i16; GROUPS];
        for group in 0..GROUPS {
            let mut sum = 0i32;
            for ii in 0..16 {
                let idx = group * 16 + ii;
                let q = nearest_int(id * chunk[idx]).clamp(-127, 127);
                qs[idx] = q as i8;
                sum += q;
            }
            bsums[group] = sum as i16;
        }
        blocks.push(BlockQ8K { d, qs, bsums });
    }
    Ok(blocks)
}

pub fn dequantize_q8_k(blocks: &[BlockQ8K]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * QK_K);
    for block in blocks {
        for &q in &block.qs {
            out.push(block.d * f32::from(q));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_error_and_exact_bsums() {
        let mut row = Vec::with_capacity(QK_K * 2);
        for i in 0..(QK_K * 2) {
            let t = (i as f32) / 40.0 - 6.4;
            row.push(t * (if i % 17 == 0 { -1.25 } else { 0.5 }));
        }
        let blocks = quantize_f32_q8_k(&row).expect("quantize");
        assert_eq!(blocks.len(), 2);
        for (block_i, block) in blocks.iter().enumerate() {
            for group in 0..GROUPS {
                let sum: i32 = block.qs[group * 16..(group + 1) * 16]
                    .iter()
                    .map(|q| i32::from(*q))
                    .sum();
                assert_eq!(i32::from(block.bsums[group]), sum, "block {block_i} group {group}");
            }
            assert!(block.d > 0.0);
        }
        let back = dequantize_q8_k(&blocks);
        let mut worst = 0.0f32;
        for (block_i, block) in blocks.iter().enumerate() {
            let base = block_i * QK_K;
            for i in 0..QK_K {
                let err = (back[base + i] - row[base + i]).abs();
                worst = worst.max(err);
                assert!(
                    err <= block.d * 0.5 + 1.0e-5,
                    "err {err} d {} at {block_i}:{i}",
                    block.d
                );
            }
        }
        assert!(worst < 0.05, "worst {worst}");
    }

    #[test]
    fn zero_block_has_zero_bsums() {
        let blocks = quantize_f32_q8_k(&[0.0; QK_K]).unwrap();
        assert_eq!(blocks[0].d, 0.0);
        assert!(blocks[0].qs.iter().all(|q| *q == 0));
        assert!(blocks[0].bsums.iter().all(|s| *s == 0));
        assert!(dequantize_q8_k(&blocks).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn rejects_partial_block() {
        assert!(quantize_f32_q8_k(&[1.0; 100]).is_err());
    }
}
