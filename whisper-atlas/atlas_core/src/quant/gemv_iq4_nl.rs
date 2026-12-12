//! ATLAS-333: Rust IQ4_NL x Q8_0 quantized GEMV kernel.
//!
//! Direct integer dot-product matrix-vector multiply for IQ4_NL weights (18B/32)
//! against Q8_0 activation blocks (34B/32) using `KVALUES_IQ4NL`.

use crate::convert::f16_to_f32;
use super::iq_tables::iq4nl_lookup;

pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const QK_IQ4_NL: usize = 32;

/// Direct IQ4_NL x Q8_0 integer dot product for `k` elements (multiple of 32).
pub fn vec_dot_iq4_nl_q8_0(w_iq4_nl: &[u8], x_q8_0: &[u8], k: usize) -> Result<f32, String> {
    if k % QK_IQ4_NL != 0 {
        return Err(format!("k={k} must be a multiple of {QK_IQ4_NL}"));
    }
    let nb = k / QK_IQ4_NL;
    if w_iq4_nl.len() != nb * IQ4_NL_BLOCK_BYTES {
        return Err(format!("w_iq4_nl len {} != {}", w_iq4_nl.len(), nb * IQ4_NL_BLOCK_BYTES));
    }
    if x_q8_0.len() != nb * Q8_0_BLOCK_BYTES {
        return Err(format!("x_q8_0 len {} != {}", x_q8_0.len(), nb * Q8_0_BLOCK_BYTES));
    }

    let mut sumf = 0.0_f32;
    for b in 0..nb {
        let wb = &w_iq4_nl[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let xb = &x_q8_0[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];

        let d_w = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
        let d_x = f16_to_f32(u16::from_le_bytes([xb[0], xb[1]]));

        let mut isum = 0_i32;
        for j in 0..16 {
            let byte = wb[2 + j];
            let w0 = i32::from(iq4nl_lookup(byte & 0x0F));
            let w1 = i32::from(iq4nl_lookup(byte >> 4));
            let x0 = i32::from(xb[2 + j] as i8);
            let x1 = i32::from(xb[2 + j + 16] as i8);
            isum += w0 * x0 + w1 * x1;
        }
        sumf += d_w * d_x * (isum as f32);
    }
    Ok(sumf)
}

/// Matrix-vector multiply `out[n] = W_iq4_nl[n, k] @ x_q8_0[k]`.
pub fn gemv_iq4_nl_q8_0(
    w_iq4_nl: &[u8],
    x_q8_0: &[u8],
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() != n {
        return Err(format!("out len {} != n={n}", out.len()));
    }
    let row_bytes = (k / QK_IQ4_NL) * IQ4_NL_BLOCK_BYTES;
    if w_iq4_nl.len() != n * row_bytes {
        return Err(format!("w_iq4_nl len {} != {}", w_iq4_nl.len(), n * row_bytes));
    }
    for row in 0..n {
        out[row] = vec_dot_iq4_nl_q8_0(&w_iq4_nl[row * row_bytes..(row + 1) * row_bytes], x_q8_0, k)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemv_iq4_nl_matches_f32_reference_within_1e3() {
        let mut w_blk = [0_u8; IQ4_NL_BLOCK_BYTES];
        w_blk[0..2].copy_from_slice(&0x3800_u16.to_le_bytes()); // d_w = 0.5
        for j in 0..16 {
            w_blk[2 + j] = ((j as u8) & 0x0F) | (((15 - j as u8) & 0x0F) << 4);
        }

        let mut x_blk = [0_u8; Q8_0_BLOCK_BYTES];
        x_blk[0..2].copy_from_slice(&0x3400_u16.to_le_bytes()); // d_x = 0.25
        for j in 0..32 {
            x_blk[2 + j] = ((j as i8 % 7) - 3) as u8;
        }

        let mut out = [0.0_f32; 1];
        gemv_iq4_nl_q8_0(&w_blk, &x_blk, 1, QK_IQ4_NL, &mut out).unwrap();

        let mut ref_sum = 0.0_f32;
        for j in 0..16 {
            let b = w_blk[2 + j];
            let w0 = (iq4nl_lookup(b & 0x0F) as f32) * 0.5;
            let w1 = (iq4nl_lookup(b >> 4) as f32) * 0.5;
            let x0 = ((x_blk[2 + j] as i8) as f32) * 0.25;
            let x1 = ((x_blk[2 + j + 16] as i8) as f32) * 0.25;
            ref_sum += w0 * x0 + w1 * x1;
        }
        let rel_err = (out[0] - ref_sum).abs() / ref_sum.abs().max(1e-6);
        assert!(rel_err < 1e-3, "rel_err={rel_err} >= 1e-3");
    }
}
