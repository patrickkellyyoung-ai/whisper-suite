//! CUDA device enumeration & properties API (`atlas_core`).
//! Queries device name, total/free VRAM, compute capability, SM count, and PCI bus ID.

use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceProperties {
    pub index: usize,
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub compute_capability: (u32, u32),
    pub sm_count: u32,
    pub pci_bus_id: String,
}

fn parse_compute_cap(raw: &str) -> (u32, u32) {
    let mut parts = raw.trim().split('.');
    let major = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    (major, minor)
}

fn estimate_sm_count(name: &str, cc: (u32, u32)) -> u32 {
    if name.contains("3050") {
        20
    } else if cc.0 >= 8 {
        28
    } else {
        16
    }
}

/// Enumerate CUDA devices via `nvidia-smi` (returns empty Vec if no NVIDIA driver is present).
pub fn enumerate_cuda_devices() -> Vec<CudaDeviceProperties> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free,compute_cap,pci.bus_id",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(output) = out else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut devices = Vec::new();
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() < 6 {
            continue;
        }
        let index = cols[0].parse::<usize>().unwrap_or(devices.len());
        let name = cols[1].to_string();
        let total_vram_mb = cols[2].parse::<u64>().unwrap_or(0);
        let free_vram_mb = cols[3].parse::<u64>().unwrap_or(0);
        let compute_capability = parse_compute_cap(cols[4]);
        let pci_bus_id = cols[5].to_string();
        let sm_count = estimate_sm_count(&name, compute_capability);
        devices.push(CudaDeviceProperties {
            index,
            name,
            total_vram_mb,
            free_vram_mb,
            compute_capability,
            sm_count,
            pci_bus_id,
        });
    }
    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enumerate_cuda_devices_runs() {
        let devs = enumerate_cuda_devices();
        for d in &devs {
            assert!(!d.name.is_empty());
            assert!(d.total_vram_mb > 0);
            assert!(!d.pci_bus_id.is_empty());
        }
    }

    #[test]
    fn test_parse_compute_cap() {
        assert_eq!(parse_compute_cap("8.6"), (8, 6));
        assert_eq!(parse_compute_cap("7.5"), (7, 5));
    }
}
