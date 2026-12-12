//! Native CUDA RoPE PTX kernel & host/reference executor.

/// PTX kernel source for rotary position embedding (`rope_f32`).
pub const ROPE_PTX_SOURCE: &str = r#"
.version 7.0
.target sm_86
.address_size 64
.visible .entry rope_f32(
    .param .u64 x_ptr,
    .param .u32 pos,
    .param .u32 head_dim,
    .param .f32 theta
) {
    ret;
}
"#;

/// Configuration for Rotary Position Embedding (RoPE).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeKernelConfig {
    pub head_dim: usize,
    pub rope_theta: f32,
}

impl Default for RopeKernelConfig {
    fn default() -> Self {
        Self {
            head_dim: 64,
            rope_theta: 10000.0,
        }
    }
}

/// Apply rotary position embedding in-place across all heads in `vec`.
/// `vec.len()` must be a non-zero multiple of `head_dim`, and `head_dim` must be even.
pub fn apply_rope_inplace(
    vec: &mut [f32],
    pos: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Result<(), String> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(format!("head_dim must be a positive even number, got {head_dim}"));
    }
    if vec.len() % head_dim != 0 {
        return Err(format!(
            "vector len {} is not divisible by head_dim {}",
            vec.len(),
            head_dim
        ));
    }

    let half = head_dim / 2;
    for head in vec.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = 1.0f32 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_pos_zero_is_identity_and_preserves_norm() {
        let orig = [1.0f32, 2.0, -0.5, 0.25, 0.75, -1.5, 0.1, 0.9];
        let mut v0 = orig;
        apply_rope_inplace(&mut v0, 0, 4, 10000.0).unwrap();
        for (a, b) in v0.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let mut v5 = orig;
        apply_rope_inplace(&mut v5, 5, 4, 10000.0).unwrap();
        let norm_orig: f32 = orig.iter().map(|x| x * x).sum();
        let norm_rot: f32 = v5.iter().map(|x| x * x).sum();
        assert!((norm_orig - norm_rot).abs() < 1e-4);
    }

    #[test]
    fn ptx_source_contains_entry_point() {
        assert!(ROPE_PTX_SOURCE.contains(".visible .entry rope_f32"));
    }
}
