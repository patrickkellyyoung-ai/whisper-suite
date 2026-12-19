//! Whisper ATLAS Native Core (`atlas_core`)
//! Day 0 Foundation: Universal tensor types, compatibility states, and C-ABI version probe.

pub mod alloc;
pub mod backend_cpu_ffi;
pub mod convert;
pub mod cuda;
pub mod cursor;
pub mod gguf;
pub mod hybrid_exec;
pub mod kv;
pub mod kv_cache;
pub mod mmap_file;
pub mod model;
pub mod moe;
pub mod moe_cpu_exec;
pub mod quant;
pub mod safetensors;
pub mod tensor;
pub mod ops;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum CompatibilityLevel {
    Discovered = 0,
    Parsed = 1,
    ArchitectureRecognized = 2,
    TensorsSupported = 3,
    BackendSupported = 4,
    InferenceVerified = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    I8 = 24,
    BF16 = 30,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl TensorDescriptor {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }
}

#[no_mangle]
pub extern "C" fn atlas_core_abi_version() -> u32 {
    1
}

#[cfg(test)]
mod errors;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abi_and_descriptor_numel() {
        assert_eq!(atlas_core_abi_version(), 1);
        let td = TensorDescriptor {
            name: "tok_emb.weight".to_string(),
            shape: vec![256, 64],
            dtype: DType::F32,
            byte_offset: 0,
            byte_len: 256 * 64 * 4,
        };
        assert_eq!(td.numel(), 16384);
        assert_eq!(CompatibilityLevel::InferenceVerified as u32, 5);
    }
}
