//! Qwen2 block support: optional QKV bias addition for Qwen2 attention.

/// Optional Q, K, V bias vectors for Qwen2 attention projections.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Qwen2QkvBias {
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
}

fn add_optional_bias(dst: &mut [f32], bias: Option<&[f32]>, label: &str) -> Result<(), String> {
    if let Some(b) = bias {
        if b.len() != dst.len() {
            return Err(format!(
                "{label} bias length mismatch: expected {}, got {}",
                dst.len(),
                b.len()
            ));
        }
        for (d, &bv) in dst.iter_mut().zip(b.iter()) {
            *d += bv;
        }
    }
    Ok(())
}

/// Apply optional Q, K, V biases in-place.
pub fn apply_qkv_bias(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    bias: &Qwen2QkvBias,
) -> Result<(), String> {
    add_optional_bias(q, bias.q_bias.as_deref(), "q")?;
    add_optional_bias(k, bias.k_bias.as_deref(), "k")?;
    add_optional_bias(v, bias.v_bias.as_deref(), "v")?;
    Ok(())
}

fn matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    if x.len() != in_dim {
        return Err(format!("input len {} != in_dim {}", x.len(), in_dim));
    }
    if w.len() != out_dim * in_dim {
        return Err(format!("weight len {} != {}*{}", w.len(), out_dim, in_dim));
    }
    let mut out = vec![0.0f32; out_dim];
    for (o, row) in out.iter_mut().zip(w.chunks_exact(in_dim)) {
        let mut acc = 0.0f32;
        for (&xi, &wi) in x.iter().zip(row.iter()) {
            acc += xi * wi;
        }
        *o = acc;
    }
    Ok(out)
}

/// Project `x` into Q, K, V and apply optional Qwen2 QKV biases.
pub fn qwen2_qkv_project(
    x: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    bias: &Qwen2QkvBias,
    hidden_dim: usize,
    kv_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let in_dim = x.len();
    let mut q = matvec(x, wq, hidden_dim, in_dim)?;
    let mut k = matvec(x, wk, kv_dim, in_dim)?;
    let mut v = matvec(x, wv, kv_dim, in_dim)?;
    apply_qkv_bias(&mut q, &mut k, &mut v, bias)?;
    Ok((q, k, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen2_qkv_matches_golden_fixture_within_1e4() {
        let x = [1.0f32, -0.5, 0.25, 2.0];
        let wq = [
            0.1, 0.2, 0.3, 0.4,
            -0.2, 0.1, 0.0, 0.5,
            0.3, -0.1, 0.2, 0.1,
            0.0, 0.4, -0.3, 0.2,
        ];
        let wk = [
            0.2, -0.1, 0.4, 0.1,
            0.5, 0.2, -0.2, 0.3,
        ];
        let wv = [
            -0.1, 0.3, 0.2, 0.4,
            0.2, -0.4, 0.1, 0.5,
        ];
        let bias = Qwen2QkvBias {
            q_bias: Some(vec![0.05, -0.1, 0.2, 0.15]),
            k_bias: Some(vec![0.1, -0.05]),
            v_bias: Some(vec![-0.2, 0.3]),
        };

        let (q, k, v) = qwen2_qkv_project(&x, &wq, &wk, &wv, &bias, 4, 2).unwrap();

        // Golden fixture values computed analytically:
        // q_no_bias = [0.875, 0.75, 0.60, 0.125] + [0.05, -0.1, 0.2, 0.15] = [0.925, 0.65, 0.80, 0.275]
        let golden_q = [0.925f32, 0.65, 0.80, 0.275];
        // k_no_bias = [0.55, 0.95] + [0.1, -0.05] = [0.65, 0.90]
        let golden_k = [0.65f32, 0.90];
        // v_no_bias = [0.60, 1.425] + [-0.2, 0.3] = [0.40, 1.725]
        let golden_v = [0.40f32, 1.725];

        for (a, b) in q.iter().zip(golden_q.iter()) {
            assert!((a - b).abs() < 1e-4, "q mismatch: {a} vs {b}");
        }
        for (a, b) in k.iter().zip(golden_k.iter()) {
            assert!((a - b).abs() < 1e-4, "k mismatch: {a} vs {b}");
        }
        for (a, b) in v.iter().zip(golden_v.iter()) {
            assert!((a - b).abs() < 1e-4, "v mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn rejects_mismatched_bias_length() {
        let mut q = [1.0, 2.0];
        let mut k = [1.0];
        let mut v = [1.0];
        let bias = Qwen2QkvBias {
            q_bias: Some(vec![0.1]),
            k_bias: None,
            v_bias: None,
        };
        assert!(apply_qkv_bias(&mut q, &mut k, &mut v, &bias).is_err());
    }
}
