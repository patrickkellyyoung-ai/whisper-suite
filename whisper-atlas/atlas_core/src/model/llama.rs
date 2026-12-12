//! Complete Llama forward pass in Rust (`atlas_core`).
//! Executes token embeddings -> N transformer blocks (RMSNorm + RoPE + Causal GQA + SwiGLU) -> final RMSNorm -> lm_head logits.

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone)]
pub struct LlamaLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LlamaWeights {
    pub tok_embeddings: Vec<f32>,
    pub layers: Vec<LlamaLayerWeights>,
    pub output_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
}

pub struct LlamaModel {
    pub config: LlamaConfig,
    pub weights: LlamaWeights,
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(weight.iter()).map(|(a, w)| a * inv * w).collect()
}

fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for c in 0..in_dim {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

fn apply_rope(vec: &mut [f32], pos: usize, head_dim: usize, num_heads: usize, theta: f32) {
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0 / theta.powf((i as f32) / (head_dim as f32));
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + 1];
            vec[base + i] = x0 * cos_a - x1 * sin_a;
            vec[base + i + 1] = x0 * sin_a + x1 * cos_a;
        }
    }
}

fn softmax_inplace(x: &mut [f32]) {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl LlamaModel {
    pub fn new(config: LlamaConfig, weights: LlamaWeights) -> Self {
        Self { config, weights }
    }

    /// Forward pass returning logits for the last token: shape `[vocab_size]`.
    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let head_dim = h_dim / cfg.num_attention_heads;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let kv_mul = cfg.num_attention_heads / cfg.num_key_value_heads;
        let seq_len = tokens.len();

        let mut hidden: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&tok| {
                let idx = (tok as usize) * h_dim;
                self.weights.tok_embeddings[idx..idx + h_dim].to_vec()
            })
            .collect();

        for layer in &self.weights.layers {
            let mut k_cache = Vec::with_capacity(seq_len);
            let mut v_cache = Vec::with_capacity(seq_len);
            let mut q_all = Vec::with_capacity(seq_len);

            for (pos, h) in hidden.iter().enumerate() {
                let norm_h = rms_norm(h, &layer.attn_norm, cfg.rms_norm_eps);
                let mut q = matvec(&layer.wq, &norm_h, h_dim, h_dim);
                let mut k = matvec(&layer.wk, &norm_h, kv_dim, h_dim);
                let v = matvec(&layer.wv, &norm_h, kv_dim, h_dim);
                apply_rope(&mut q, pos, head_dim, cfg.num_attention_heads, cfg.rope_theta);
                apply_rope(&mut k, pos, head_dim, cfg.num_key_value_heads, cfg.rope_theta);
                q_all.push(q);
                k_cache.push(k);
                v_cache.push(v);
            }

            for pos in 0..seq_len {
                let mut attn_out = vec![0.0f32; h_dim];
                let scale = 1.0 / (head_dim as f32).sqrt();
                for head in 0..cfg.num_attention_heads {
                    let kv_head = head / kv_mul;
                    let q_slice = &q_all[pos][head * head_dim..(head + 1) * head_dim];
                    let mut scores = vec![0.0f32; pos + 1];
                    for t in 0..=pos {
                        let k_slice = &k_cache[t][kv_head * head_dim..(kv_head + 1) * head_dim];
                        let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(a, b)| a * b).sum();
                        scores[t] = dot * scale;
                    }
                    softmax_inplace(&mut scores);
                    for t in 0..=pos {
                        let v_slice = &v_cache[t][kv_head * head_dim..(kv_head + 1) * head_dim];
                        let w = scores[t];
                        for d in 0..head_dim {
                            attn_out[head * head_dim + d] += w * v_slice[d];
                        }
                    }
                }
                let proj = matvec(&layer.wo, &attn_out, h_dim, h_dim);
                for d in 0..h_dim {
                    hidden[pos][d] += proj[d];
                }

                let norm_ffn = rms_norm(&hidden[pos], &layer.ffn_norm, cfg.rms_norm_eps);
                let gate = matvec(&layer.w_gate, &norm_ffn, cfg.intermediate_size, h_dim);
                let up = matvec(&layer.w_up, &norm_ffn, cfg.intermediate_size, h_dim);
                let act: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect();
                let down = matvec(&layer.w_down, &act, h_dim, cfg.intermediate_size);
                for d in 0..h_dim {
                    hidden[pos][d] += down[d];
                }
            }
        }

        let last = rms_norm(&hidden[seq_len - 1], &self.weights.output_norm, cfg.rms_norm_eps);
        matvec(&self.weights.lm_head, &last, cfg.vocab_size, h_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama_forward_tiny() {
        let cfg = LlamaConfig {
            vocab_size: 4,
            hidden_size: 4,
            intermediate_size: 4,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let layer = LlamaLayerWeights {
            attn_norm: vec![1.0; 4],
            wq: vec![0.1; 16],
            wk: vec![0.1; 16],
            wv: vec![0.1; 16],
            wo: vec![0.1; 16],
            ffn_norm: vec![1.0; 4],
            w_gate: vec![0.1; 16],
            w_up: vec![0.1; 16],
            w_down: vec![0.1; 16],
        };
        let weights = LlamaWeights {
            tok_embeddings: (0..16).map(|i| (i as f32) * 0.05).collect(),
            layers: vec![layer],
            output_norm: vec![1.0; 4],
            lm_head: vec![0.2; 16],
        };
        let model = LlamaModel::new(cfg, weights);
        let logits = model.forward(&[0, 1, 2]);
        assert_eq!(logits.len(), 4);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
