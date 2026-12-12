//! ATLAS-108: Grouped-Query Causal Attention (GQA) CPU kernel.
//!
//! Implements Q/K/V head grouping (`n_heads % n_kv_heads == 0`),
//! scaled dot-product attention, causal masking with `pos_offset`,
//! numerically stable softmax, and weighted V sum.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionError {
    InvalidHeads { n_heads: usize, n_kv_heads: usize },
    InvalidShape { expected: usize, actual: usize, name: &'static str },
    ZeroDim(&'static str),
}

impl fmt::Display for AttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeads { n_heads, n_kv_heads } => {
                write!(f, "invalid GQA head config: n_heads={n_heads}, n_kv_heads={n_kv_heads}")
            }
            Self::InvalidShape { expected, actual, name } => {
                write!(f, "invalid {name} length: expected {expected}, got {actual}")
            }
            Self::ZeroDim(name) => write!(f, "{name} must be > 0"),
        }
    }
}

impl std::error::Error for AttentionError {}

/// Compute Grouped-Query Causal Attention (GQA) in `f32`.
///
/// Layout:
/// - `q`: `[seq_q, n_heads, head_dim]`
/// - `k`: `[seq_kv, n_kv_heads, head_dim]`
/// - `v`: `[seq_kv, n_kv_heads, head_dim]`
/// - `out`: `[seq_q, n_heads, head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn gqa_causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    out: &mut [f32],
) -> Result<(), AttentionError> {
    if head_dim == 0 {
        return Err(AttentionError::ZeroDim("head_dim"));
    }
    if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(AttentionError::InvalidHeads { n_heads, n_kv_heads });
    }
    let exp_q = seq_q * n_heads * head_dim;
    let exp_kv = seq_kv * n_kv_heads * head_dim;
    if q.len() != exp_q {
        return Err(AttentionError::InvalidShape { expected: exp_q, actual: q.len(), name: "q" });
    }
    if k.len() != exp_kv {
        return Err(AttentionError::InvalidShape { expected: exp_kv, actual: k.len(), name: "k" });
    }
    if v.len() != exp_kv {
        return Err(AttentionError::InvalidShape { expected: exp_kv, actual: v.len(), name: "v" });
    }
    if out.len() != exp_q {
        return Err(AttentionError::InvalidShape { expected: exp_q, actual: out.len(), name: "out" });
    }

    let group_size = n_heads / n_kv_heads;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0_f32; seq_kv];

    for qi in 0..seq_q {
        let max_k = (pos_offset + qi + 1).min(seq_kv);
        for h in 0..n_heads {
            let kv_h = h / group_size;
            let q_base = (qi * n_heads + h) * head_dim;
            let q_vec = &q[q_base..q_base + head_dim];

            let mut max_score = f32::NEG_INFINITY;
            for ki in 0..max_k {
                let k_base = (ki * n_kv_heads + kv_h) * head_dim;
                let k_vec = &k[k_base..k_base + head_dim];
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += f64::from(q_vec[d]) * f64::from(k_vec[d]);
                }
                let s = (dot as f32) * scale;
                scores[ki] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let out_base = (qi * n_heads + h) * head_dim;
            let out_vec = &mut out[out_base..out_base + head_dim];
            out_vec.fill(0.0);

            if max_k == 0 {
                continue;
            }

            let mut sum_exp = 0.0_f64;
            for ki in 0..max_k {
                let w = f64::from(scores[ki] - max_score).exp();
                scores[ki] = w as f32;
                sum_exp += w;
            }
            let inv_sum = 1.0_f64 / sum_exp;

            for ki in 0..max_k {
                let prob = f64::from(scores[ki]) * inv_sum;
                let v_base = (ki * n_kv_heads + kv_h) * head_dim;
                let v_vec = &v[v_base..v_base + head_dim];
                for d in 0..head_dim {
                    out_vec[d] += (prob * f64::from(v_vec[d])) as f32;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gqa_4q_2kv_causal_matches_reference() {
        let seq_q = 2;
        let seq_kv = 2;
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 2;

        // Deterministic Q, K, V
        let q = vec![
            1.0, 0.0,  0.0, 1.0,  1.0, 1.0,  -1.0, 0.5, // qi=0
            0.5, -0.5, 1.0, 0.0,  0.0, 1.0,  0.2, 0.8,  // qi=1
        ];
        let k = vec![
            1.0, 0.0,  0.0, 1.0, // ki=0
            0.0, 1.0,  1.0, 0.0, // ki=1
        ];
        let v = vec![
            1.0, 2.0,  3.0, 4.0, // ki=0
            5.0, 6.0,  7.0, 8.0, // ki=1
        ];
        let mut out = vec![0.0_f32; q.len()];

        gqa_causal_attention(&q, &k, &v, seq_q, seq_kv, n_heads, n_kv_heads, head_dim, 0, &mut out)
            .expect("gqa_causal_attention failed");

        // At qi=0, causal mask only allows ki=0, so out[0, h] == v[0, h/2]
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[1] - 2.0).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);
        assert!((out[3] - 2.0).abs() < 1e-6);
        assert!((out[4] - 3.0).abs() < 1e-6);
        assert!((out[5] - 4.0).abs() < 1e-6);
        assert!((out[6] - 3.0).abs() < 1e-6);
        assert!((out[7] - 4.0).abs() < 1e-6);

        // At qi=1, h=0 (kv_h=0), q=[0.5, -0.5], k0=[1,0], k1=[0,1]
        let scale = 1.0_f32 / 2.0_f32.sqrt();
        let s0 = 0.5 * scale;
        let s1 = -0.5 * scale;
        let m = s0.max(s1);
        let w0 = (s0 - m).exp();
        let w1 = (s1 - m).exp();
        let p0 = w0 / (w0 + w1);
        let p1 = w1 / (w0 + w1);
        let exp0 = p0 * 1.0 + p1 * 5.0;
        let exp1 = p0 * 2.0 + p1 * 6.0;
        assert!((out[8] - exp0).abs() < 1e-5);
        assert!((out[9] - exp1).abs() < 1e-5);
    }

    #[test]
    fn rejects_invalid_head_grouping() {
        let mut out = vec![0.0; 6];
        let err = gqa_causal_attention(&[0.0; 6], &[0.0; 4], &[0.0; 4], 1, 1, 3, 2, 2, 0, &mut out)
            .unwrap_err();
        assert!(matches!(err, AttentionError::InvalidHeads { n_heads: 3, n_kv_heads: 2 }));
    }
}
