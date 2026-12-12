//! ATLAS-114: Complete Llama Transformer block in Rust.
//!
//! Wires: RMSNorm -> QKV -> RoPE -> GQA -> O_proj -> Residual -> RMSNorm -> SwiGLU -> Residual.

use crate::ops::attention::gqa_causal_attention;

#[derive(Debug, Clone, Copy)]
pub struct LlamaBlockConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct LlamaBlockWeights<'a> {
    pub attn_norm: &'a [f32], // [hidden_size]
    pub wq: &'a [f32],        // [n_heads * head_dim, hidden_size]
    pub wk: &'a [f32],        // [n_kv_heads * head_dim, hidden_size]
    pub wv: &'a [f32],        // [n_kv_heads * head_dim, hidden_size]
    pub wo: &'a [f32],        // [hidden_size, n_heads * head_dim]
    pub ffn_norm: &'a [f32],  // [hidden_size]
    pub w_gate: &'a [f32],    // [intermediate_size, hidden_size]
    pub w_up: &'a [f32],      // [intermediate_size, hidden_size]
    pub w_down: &'a [f32],    // [hidden_size, intermediate_size]
}

fn rms_norm_rows(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32, out: &mut [f32]) {
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let o = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0_f64;
        for &v in row {
            ss += f64::from(v) * f64::from(v);
        }
        let inv_rms = 1.0_f64 / ((ss / dim as f64) + f64::from(eps)).sqrt();
        for i in 0..dim {
            o[i] = (f64::from(row[i]) * inv_rms * f64::from(weight[i])) as f32;
        }
    }
}

/// Linear projection: `out[m, n] = x[m, k] @ w[n, k]^T`.
fn linear_nt(x: &[f32], w: &[f32], m: usize, n: usize, k: usize, out: &mut [f32]) {
    for i in 0..m {
        let x_row = &x[i * k..(i + 1) * k];
        for j in 0..n {
            let w_row = &w[j * k..(j + 1) * k];
            let mut acc = 0.0_f64;
            for l in 0..k {
                acc += f64::from(x_row[l]) * f64::from(w_row[l]);
            }
            out[i * n + j] = acc as f32;
        }
    }
}

fn apply_rope(
    x: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    for s in 0..seq_len {
        let pos = (pos_offset + s) as f64;
        for h in 0..n_heads {
            let base = (s * n_heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0_f64 / f64::from(theta).powf((2 * i) as f64 / head_dim as f64);
                let angle = pos * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = f64::from(x[base + i]);
                let x1 = f64::from(x[base + i + half]);
                x[base + i] = (x0 * cos_a - x1 * sin_a) as f32;
                x[base + i + half] = (x0 * sin_a + x1 * cos_a) as f32;
            }
        }
    }
}

pub fn llama_block_forward(
    x: &[f32],
    seq_len: usize,
    pos_offset: usize,
    cfg: &LlamaBlockConfig,
    w: &LlamaBlockWeights<'_>,
    out: &mut [f32],
) -> Result<(), String> {
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let head_dim = d / cfg.n_heads;
    let kv_dim = cfg.n_kv_heads * head_dim;

    if x.len() != seq_len * d || out.len() != seq_len * d {
        return Err("x/out length mismatch".to_string());
    }

    let mut x_norm = vec![0.0_f32; seq_len * d];
    rms_norm_rows(x, w.attn_norm, seq_len, d, cfg.rms_norm_eps, &mut x_norm);

    let mut q = vec![0.0_f32; seq_len * d];
    let mut k = vec![0.0_f32; seq_len * kv_dim];
    let mut v = vec![0.0_f32; seq_len * kv_dim];
    linear_nt(&x_norm, w.wq, seq_len, d, d, &mut q);
    linear_nt(&x_norm, w.wk, seq_len, kv_dim, d, &mut k);
    linear_nt(&x_norm, w.wv, seq_len, kv_dim, d, &mut v);

    apply_rope(&mut q, seq_len, cfg.n_heads, head_dim, pos_offset, cfg.rope_theta);
    apply_rope(&mut k, seq_len, cfg.n_kv_heads, head_dim, pos_offset, cfg.rope_theta);

    let mut attn_out = vec![0.0_f32; seq_len * d];
    gqa_causal_attention(
        &q,
        &k,
        &v,
        seq_len,
        seq_len,
        cfg.n_heads,
        cfg.n_kv_heads,
        head_dim,
        pos_offset,
        &mut attn_out,
    )
    .map_err(|e| e.to_string())?;

    let mut o_proj = vec![0.0_f32; seq_len * d];
    linear_nt(&attn_out, w.wo, seq_len, d, d, &mut o_proj);

    let mut h_mid = vec![0.0_f32; seq_len * d];
    for i in 0..seq_len * d {
        h_mid[i] = x[i] + o_proj[i];
    }

    let mut ffn_norm = vec![0.0_f32; seq_len * d];
    rms_norm_rows(&h_mid, w.ffn_norm, seq_len, d, cfg.rms_norm_eps, &mut ffn_norm);

    let mut gate = vec![0.0_f32; seq_len * inter];
    let mut up = vec![0.0_f32; seq_len * inter];
    linear_nt(&ffn_norm, w.w_gate, seq_len, inter, d, &mut gate);
    linear_nt(&ffn_norm, w.w_up, seq_len, inter, d, &mut up);

    let mut swiglu = vec![0.0_f32; seq_len * inter];
    for i in 0..seq_len * inter {
        let g = f64::from(gate[i]);
        let silu_g = g / (1.0_f64 + (-g).exp());
        swiglu[i] = (silu_g * f64::from(up[i])) as f32;
    }

    let mut mlp_out = vec![0.0_f32; seq_len * d];
    linear_nt(&swiglu, w.w_down, seq_len, d, inter, &mut mlp_out);

    for i in 0..seq_len * d {
        out[i] = h_mid[i] + mlp_out[i];
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_block_forward_runs_and_matches_zero_residual_identity() {
        let cfg = LlamaBlockConfig {
            hidden_size: 4,
            intermediate_size: 8,
            n_heads: 2,
            n_kv_heads: 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let ones = vec![1.0_f32; 4];
        let zeros_4x4 = vec![0.0_f32; 16];
        let zeros_2x4 = vec![0.0_f32; 8];
        let zeros_8x4 = vec![0.0_f32; 32];
        let w = LlamaBlockWeights {
            attn_norm: &ones,
            wq: &zeros_4x4,
            wk: &zeros_2x4,
            wv: &zeros_2x4,
            wo: &zeros_4x4,
            ffn_norm: &ones,
            w_gate: &zeros_8x4,
            w_up: &zeros_8x4,
            w_down: &zeros_8x4,
        };
        let x = vec![0.5, -1.0, 2.0, 0.25, -0.5, 1.0, -2.0, 0.75];
        let mut out = vec![0.0_f32; 8];
        llama_block_forward(&x, 2, 0, &cfg, &w, &mut out).unwrap();
        for (a, b) in x.iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}
