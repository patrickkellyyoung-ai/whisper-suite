//! Full Native CUDA forward pass (PyTorch-free) for Llama/Qwen2 models.

use crate::cuda::block::{
    cpu_transformer_block_f32, cuda_transformer_block_f32, TransformerBlockWeights,
};
use crate::cuda::kernels::rmsnorm::{cpu_rmsnorm_f32, cuda_rmsnorm_f32};

/// Full model weights for end-to-end native CUDA forward pass.
pub struct CudaModelWeights {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<TransformerBlockWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub eps: f32,
}

fn embed_lookup(token_ids: &[u32], embed_tokens: &[f32], hidden_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(token_ids.len() * hidden_dim);
    for &tid in token_ids {
        let idx = tid as usize;
        let start = idx * hidden_dim;
        out.extend_from_slice(&embed_tokens[start..start + hidden_dim]);
    }
    out
}

fn project_lm_head(
    hidden: &[f32],
    lm_head: &[f32],
    seq_len: usize,
    vocab_size: usize,
    hidden_dim: usize,
) -> Vec<f32> {
    let mut logits = vec![0.0f32; seq_len * vocab_size];
    for r in 0..seq_len {
        for v in 0..vocab_size {
            let mut acc = 0.0f32;
            for d in 0..hidden_dim {
                acc += hidden[r * hidden_dim + d] * lm_head[v * hidden_dim + d];
            }
            logits[r * vocab_size + v] = acc;
        }
    }
    logits
}

/// Golden CPU reference forward pass.
pub fn cpu_model_forward_f32(token_ids: &[u32], w: &CudaModelWeights) -> Vec<f32> {
    let seq_len = token_ids.len();
    let mut h = embed_lookup(token_ids, &w.embed_tokens, w.hidden_dim);
    for layer in &w.layers {
        h = cpu_transformer_block_f32(&h, seq_len, layer);
    }
    let normed = cpu_rmsnorm_f32(&h, &w.final_norm, seq_len, w.hidden_dim, w.eps);
    project_lm_head(&normed, &w.lm_head, seq_len, w.vocab_size, w.hidden_dim)
}

/// Full native CUDA forward pass (PyTorch-free) on RTX 3050.
pub fn cuda_model_forward_f32(
    token_ids: &[u32],
    w: &CudaModelWeights,
) -> Result<Vec<f32>, String> {
    let seq_len = token_ids.len();
    if seq_len == 0 {
        return Ok(Vec::new());
    }
    let mut h = embed_lookup(token_ids, &w.embed_tokens, w.hidden_dim);
    for layer in &w.layers {
        h = cuda_transformer_block_f32(&h, seq_len, layer)?;
    }
    let normed = cuda_rmsnorm_f32(&h, &w.final_norm, seq_len, w.hidden_dim, w.eps)?;
    Ok(project_lm_head(
        &normed,
        &w.lm_head,
        seq_len,
        w.vocab_size,
        w.hidden_dim,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_model_forward_matches_golden() {
        let vocab_size = 32usize;
        let d = 16usize;
        let inter = 32usize;
        let mk = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * scale).collect()
        };

        let layer = TransformerBlockWeights {
            hidden_dim: d,
            intermediate_dim: inter,
            attn_norm: vec![1.0; d],
            wq: mk(d * d, 0.04),
            wk: mk(d * d, 0.04),
            wv: mk(d * d, 0.04),
            wo: mk(d * d, 0.04),
            ffn_norm: vec![1.0; d],
            w_gate: mk(inter * d, 0.04),
            w_up: mk(inter * d, 0.04),
            w_down: mk(d * inter, 0.04),
            eps: 1e-5,
        };

        let weights = CudaModelWeights {
            vocab_size,
            hidden_dim: d,
            embed_tokens: mk(vocab_size * d, 0.08),
            layers: vec![layer],
            final_norm: vec![1.0; d],
            lm_head: mk(vocab_size * d, 0.05),
            eps: 1e-5,
        };

        let tokens = [1u32, 5, 12, 3];
        let golden = cpu_model_forward_f32(&tokens, &weights);
        let gpu = cuda_model_forward_f32(&tokens, &weights)
            .expect("CUDA model forward pass should succeed on GPU");

        assert_eq!(golden.len(), gpu.len());
        let max_diff = golden
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Model forward GPU/golden max_diff={max_diff} exceeded 1e-4"
        );
    }
}
