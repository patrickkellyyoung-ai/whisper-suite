//! C ABI quantized row-slicing and GEMV API (`atlas_dequant_rows`, `atlas_quant_gemv`).

use std::slice;

use crate::quant::gemv_q5_k::{
    dequantize_q5_k_block, gemv_q5_k_q8_k, quantize_q8_k_block,
};
use crate::quant::q5_legacy::f16_to_f32;
use crate::quant::q6_k::dequantize_q6_k_block;

pub const QUANT_Q8_0: u32 = 8;
pub const QUANT_Q4_K: u32 = 12;
pub const QUANT_Q5_K: u32 = 13;
pub const QUANT_Q6_K: u32 = 14;

fn dequant_q8_0_block(block: &[u8]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; 32];
    for i in 0..32 {
        out[i] = d * ((block[2 + i] as i8) as f32);
    }
    out
}

fn dequant_q4_k_block(block: &[u8]) -> [f32; 256] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    let mut out = [0.0f32; 256];
    let mut is = 0usize;
    for j in 0..4 {
        let q = &qs[j * 32..(j + 1) * 32];
        let (sc1, m1) = if is < 4 {
            (scales[is] & 63, scales[is + 4] & 63)
        } else {
            (
                (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4),
                (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4),
            )
        };
        let (sc2, m2) = if is + 1 < 4 {
            (scales[is + 1] & 63, scales[is + 5] & 63)
        } else {
            (
                (scales[is + 5] & 0x0F) | ((scales[is - 3] >> 6) << 4),
                (scales[is + 5] >> 4) | ((scales[is + 1] >> 6) << 4),
            )
        };
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);
        for l in 0..32 {
            out[j * 64 + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
            out[j * 64 + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
        }
        is += 2;
    }
    out
}

/// C ABI: dequantize `rows` rows of width `k` into `dst`. Returns 0 on success, negative on error.
#[no_mangle]
pub unsafe extern "C" fn atlas_dequant_rows(
    kind: u32,
    src: *const u8,
    dst: *mut f32,
    rows: usize,
    k: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || k == 0 || rows == 0 {
        return -1;
    }
    let (block_elems, block_bytes) = match kind {
        QUANT_Q8_0 => (32usize, 34usize),
        QUANT_Q4_K => (256usize, 144usize),
        QUANT_Q5_K => (256usize, 176usize),
        QUANT_Q6_K => (256usize, 210usize),
        _ => return -2,
    };
    if k % block_elems != 0 {
        return -3;
    }
    let blocks_per_row = k / block_elems;
    let total_src = rows * blocks_per_row * block_bytes;
    let src_slice = slice::from_raw_parts(src, total_src);
    let dst_slice = slice::from_raw_parts_mut(dst, rows * k);

    for r in 0..rows {
        for b in 0..blocks_per_row {
            let s_off = (r * blocks_per_row + b) * block_bytes;
            let d_off = r * k + b * block_elems;
            let blk = &src_slice[s_off..s_off + block_bytes];
            match kind {
                QUANT_Q8_0 => {
                    let dec = dequant_q8_0_block(blk);
                    dst_slice[d_off..d_off + 32].copy_from_slice(&dec);
                }
                QUANT_Q4_K => {
                    let dec = dequant_q4_k_block(blk);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                QUANT_Q5_K => {
                    let arr: &[u8; 176] = blk.try_into().unwrap();
                    let dec = dequantize_q5_k_block(arr);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                QUANT_Q6_K => {
                    let arr: &[u8; 210] = blk.try_into().unwrap();
                    let dec = dequantize_q6_k_block(arr);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                _ => return -2,
            }
        }
    }
    0
}

/// C ABI: compute quantized GEMV `y_out[r] = dot(w[r], x_f32)` for `rows` rows of width `k`.
#[no_mangle]
pub unsafe extern "C" fn atlas_quant_gemv(
    kind: u32,
    w_ptr: *const u8,
    x_f32: *const f32,
    y_out: *mut f32,
    rows: usize,
    k: usize,
) -> i32 {
    if w_ptr.is_null() || x_f32.is_null() || y_out.is_null() || rows == 0 || k == 0 {
        return -1;
    }
    let x = slice::from_raw_parts(x_f32, k);
    let y = slice::from_raw_parts_mut(y_out, rows);

    if kind == QUANT_Q5_K && k % 256 == 0 {
        let nb = k / 256;
        let w_slice = slice::from_raw_parts(w_ptr, rows * nb * 176);
        let mut x_q8 = Vec::with_capacity(nb * 292);
        for b in 0..nb {
            let arr: &[f32; 256] = x[b * 256..(b + 1) * 256].try_into().unwrap();
            x_q8.extend_from_slice(&quantize_q8_k_block(arr));
        }
        match gemv_q5_k_q8_k(w_slice, &x_q8, rows, k) {
            Ok(res) => {
                y.copy_from_slice(&res);
                return 0;
            }
            Err(_) => return -4,
        }
    }

    let mut dequant = vec![0.0f32; rows * k];
    let rc = atlas_dequant_rows(kind, w_ptr, dequant.as_mut_ptr(), rows, k);
    if rc != 0 {
        return rc;
    }
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..k {
            acc += dequant[r * k + c] * x[c];
        }
        y[r] = acc;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_quant_roundtrip_all_kinds() {
        let k = 256usize;
        let rows = 2usize;
        let x: Vec<f32> = (0..k).map(|i| ((i % 16) as f32 + 1.0) * 0.05).collect();

        for &(kind, block_bytes, blocks_per_row) in &[
            (QUANT_Q8_0, 34usize, k / 32),
            (QUANT_Q4_K, 144usize, k / 256),
            (QUANT_Q5_K, 176usize, k / 256),
            (QUANT_Q6_K, 210usize, k / 256),
        ] {
            let mut w = vec![0u8; rows * blocks_per_row * block_bytes];
            for (idx, byte) in w.iter_mut().enumerate() {
                *byte = ((idx * 17 + 3) & 0xFF) as u8;
            }
            // Set valid fp16 scales (0x3400 = 0.25) at block start
            for b in 0..(rows * blocks_per_row) {
                let off = b * block_bytes;
                w[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
            }

            let mut dequant = vec![0.0f32; rows * k];
            let mut y = vec![0.0f32; rows];
            unsafe {
                assert_eq!(atlas_dequant_rows(kind, w.as_ptr(), dequant.as_mut_ptr(), rows, k), 0);
                assert_eq!(atlas_quant_gemv(kind, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows, k), 0);
            }
            assert!(y.iter().all(|v| v.is_finite()), "Expected finite GEMV output for kind {kind}");
        }
    }
}
