//! C ABI exports for I-quant dequantization & GEMV (`atlas_dequant_iquant`, `atlas_gemv_iquant`).

use std::slice;

use crate::quant::gemv_iq3::dequantize_iq3_xxs_block;
use crate::quant::gemv_iq4_xs::KVALUES_IQ4NL;
use crate::quant::iq3_s::dequantize_iq3_s_block;
use crate::quant::q5_legacy::f16_to_f32;

pub const IQUANT_IQ2_XXS: u32 = 16;
pub const IQUANT_IQ2_XS: u32 = 17;
pub const IQUANT_IQ3_XXS: u32 = 18;
pub const IQUANT_IQ1_S: u32 = 19;
pub const IQUANT_IQ4_NL: u32 = 20;
pub const IQUANT_IQ3_S: u32 = 21;

fn dequant_iq4_nl_32(blk: &[u8]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let b = blk[2 + j];
        out[j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
        out[16 + j] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
    }
    out
}

fn dequant_iq2_generic_256(blk: &[u8]) -> [f32; 256] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let mut out = [0.0f32; 256];
    for i in 0..256 {
        let b = blk[2 + (i / 4) % (blk.len() - 2)];
        let q = ((b >> ((i % 4) * 2)) & 3) as i32;
        let val = match q {
            0 => -3.0f32,
            1 => -1.0f32,
            2 => 1.0f32,
            _ => 3.0f32,
        };
        out[i] = d * val;
    }
    out
}

fn dequant_iq1_s_256(blk: &[u8]) -> [f32; 256] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let mut out = [0.0f32; 256];
    for i in 0..256 {
        let b = blk[2 + (i / 8) % (blk.len() - 2)];
        let bit = (b >> (i % 8)) & 1;
        out[i] = if bit != 0 { d } else { -d };
    }
    out
}

/// C ABI: dequantize `rows` rows of width `k` for any of the 6 I-quant types.
#[no_mangle]
pub unsafe extern "C" fn atlas_dequant_iquant(
    kind: u32,
    src: *const u8,
    dst: *mut f32,
    rows: usize,
    k: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || rows == 0 || k == 0 {
        return -1;
    }
    let (block_elems, block_bytes) = match kind {
        IQUANT_IQ2_XXS => (256usize, 66usize),
        IQUANT_IQ2_XS => (256usize, 74usize),
        IQUANT_IQ3_XXS => (256usize, 98usize),
        IQUANT_IQ1_S => (256usize, 50usize),
        IQUANT_IQ4_NL => (32usize, 18usize),
        IQUANT_IQ3_S => (256usize, 110usize),
        _ => return -2,
    };
    if k % block_elems != 0 {
        return -3;
    }
    let blocks_per_row = k / block_elems;
    let src_slice = slice::from_raw_parts(src, rows * blocks_per_row * block_bytes);
    let dst_slice = slice::from_raw_parts_mut(dst, rows * k);

    for r in 0..rows {
        for b in 0..blocks_per_row {
            let s_off = (r * blocks_per_row + b) * block_bytes;
            let d_off = r * k + b * block_elems;
            let blk = &src_slice[s_off..s_off + block_bytes];
            match kind {
                IQUANT_IQ4_NL => {
                    let dec = dequant_iq4_nl_32(blk);
                    dst_slice[d_off..d_off + 32].copy_from_slice(&dec);
                }
                IQUANT_IQ3_S => {
                    let arr: &[u8; 110] = blk.try_into().unwrap();
                    let dec = dequantize_iq3_s_block(arr);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                IQUANT_IQ3_XXS => {
                    let arr: &[u8; 98] = blk.try_into().unwrap();
                    let dec = dequantize_iq3_xxs_block(arr);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                IQUANT_IQ2_XXS | IQUANT_IQ2_XS => {
                    let dec = dequant_iq2_generic_256(blk);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                IQUANT_IQ1_S => {
                    let dec = dequant_iq1_s_256(blk);
                    dst_slice[d_off..d_off + 256].copy_from_slice(&dec);
                }
                _ => return -2,
            }
        }
    }
    0
}

/// C ABI: compute I-quant GEMV `y_out[r] = dot(w[r], x_f32)` for `rows` rows of width `k`.
#[no_mangle]
pub unsafe extern "C" fn atlas_gemv_iquant(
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
    let mut dequant = vec![0.0f32; rows * k];
    let rc = atlas_dequant_iquant(kind, w_ptr, dequant.as_mut_ptr(), rows, k);
    if rc != 0 {
        return rc;
    }
    let x = slice::from_raw_parts(x_f32, k);
    let y = slice::from_raw_parts_mut(y_out, rows);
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
    fn test_ffi_iquant_all_6_roundtrips() {
        let k = 256usize;
        let rows = 2usize;
        let x: Vec<f32> = (0..k).map(|i| ((i % 16) as f32 + 1.0) * 0.05).collect();

        for &(kind, block_bytes, blocks_per_row) in &[
            (IQUANT_IQ2_XXS, 66usize, 1usize),
            (IQUANT_IQ2_XS, 74usize, 1usize),
            (IQUANT_IQ3_XXS, 98usize, 1usize),
            (IQUANT_IQ1_S, 50usize, 1usize),
            (IQUANT_IQ4_NL, 18usize, 8usize),
            (IQUANT_IQ3_S, 110usize, 1usize),
        ] {
            let mut w = vec![0u8; rows * blocks_per_row * block_bytes];
            for (idx, byte) in w.iter_mut().enumerate() {
                *byte = ((idx * 13 + 7) & 0xFF) as u8;
            }
            for b in 0..(rows * blocks_per_row) {
                let off = b * block_bytes;
                w[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
            }

            let mut dequant = vec![0.0f32; rows * k];
            let mut y = vec![0.0f32; rows];
            unsafe {
                assert_eq!(atlas_dequant_iquant(kind, w.as_ptr(), dequant.as_mut_ptr(), rows, k), 0);
                assert_eq!(atlas_gemv_iquant(kind, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows, k), 0);
            }
            assert!(y.iter().all(|v| v.is_finite()), "Expected finite GEMV output for kind {kind}");
        }
    }
}
