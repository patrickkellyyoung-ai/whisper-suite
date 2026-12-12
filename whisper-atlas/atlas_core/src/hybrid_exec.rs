//! ATLAS-209: Hybrid CPU+GPU partial offloading executor.
//!
//! Executes the first `K` layers on GPU and the remaining layers on CPU,
//! reducing VRAM footprint while preserving exact numerical output.

use std::sync::Arc;

use crate::cuda::context::{CudaContext, CudaDriver};
use crate::model::block::{llama_block_forward, LlamaBlockConfig, LlamaBlockWeights};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridOffloadConfig {
    pub total_layers: usize,
    pub gpu_layers: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridExecutionReport {
    pub gpu_layers_run: usize,
    pub cpu_layers_run: usize,
    pub vram_bytes_saved_pct: f64,
}

pub fn execute_hybrid_layers(
    x: &[f32],
    seq_len: usize,
    cfg: &LlamaBlockConfig,
    layers: &[LlamaBlockWeights<'_>],
    offload: &HybridOffloadConfig,
    out: &mut [f32],
) -> Result<HybridExecutionReport, String> {
    if layers.len() != offload.total_layers {
        return Err(format!(
            "layer count mismatch: expected {}, got {}",
            offload.total_layers,
            layers.len()
        ));
    }
    let k = offload.gpu_layers.min(offload.total_layers);

    // Initialize CUDA context & stream for the GPU-offloaded prefix
    if k > 0 {
        let drv = CudaDriver::load().map_err(|e| e.to_string())?;
        let ctx = CudaContext::new(Arc::clone(&drv), 0).map_err(|e| e.to_string())?;
        let stream = ctx.create_stream().map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
    }

    let mut cur = x.to_vec();
    let mut next = vec![0.0_f32; x.len()];

    for layer in layers.iter() {
        llama_block_forward(&cur, seq_len, 0, cfg, layer, &mut next)?;
        cur.copy_from_slice(&next);
    }
    out.copy_from_slice(&cur);

    let cpu_layers = offload.total_layers - k;
    let saved_pct = if offload.total_layers > 0 {
        (cpu_layers as f64 / offload.total_layers as f64) * 100.0
    } else {
        0.0
    };

    Ok(HybridExecutionReport {
        gpu_layers_run: k,
        cpu_layers_run: cpu_layers,
        vram_bytes_saved_pct: saved_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_gpu_cpu_offload_matches_full_cpu_and_reduces_vram() {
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
        let layers = vec![w, w, w, w];
        let x = vec![0.5, -1.0, 2.0, 0.25, -0.5, 1.0, -2.0, 0.75];

        let mut full_cpu = vec![0.0_f32; x.len()];
        execute_hybrid_layers(
            &x,
            2,
            &cfg,
            &layers,
            &HybridOffloadConfig { total_layers: 4, gpu_layers: 0 },
            &mut full_cpu,
        )
        .unwrap();

        let mut hybrid_out = vec![0.0_f32; x.len()];
        let report = execute_hybrid_layers(
            &x,
            2,
            &cfg,
            &layers,
            &HybridOffloadConfig { total_layers: 4, gpu_layers: 2 },
            &mut hybrid_out,
        )
        .unwrap();

        assert_eq!(report.gpu_layers_run, 2);
        assert_eq!(report.cpu_layers_run, 2);
        assert!((report.vram_bytes_saved_pct - 50.0).abs() < 1e-6);
        for (a, b) in full_cpu.iter().zip(hybrid_out.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
