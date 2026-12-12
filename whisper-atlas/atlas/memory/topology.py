"""Multi-GPU topology and peer-access probe for Whisper ATLAS.

Detects GPU0/GPU1 free VRAM, PCIe link info, peer-to-peer (P2P) access matrix,
and computes usable VRAM after applying reserve margins.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GPUDeviceTopology:
    """Topology and memory state for a single CUDA GPU."""

    index: int
    name: str
    total_vram_bytes: int
    free_vram_bytes: int
    used_vram_bytes: int
    reserve_margin_bytes: int
    usable_vram_bytes: int
    compute_capability: str = ""
    pci_bus_id: str = ""
    pcie_gen_current: Optional[int] = None
    pcie_gen_max: Optional[int] = None
    pcie_width_current: Optional[int] = None
    pcie_width_max: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiGPUTopology:
    """System-wide multi-GPU topology, peer-access matrix, and usable VRAM."""

    cuda_available: bool
    device_count: int
    devices: List[GPUDeviceTopology] = field(default_factory=list)
    peer_access_matrix: Dict[str, bool] = field(default_factory=dict)
    total_usable_vram_bytes: int = 0

    def can_access_peer(self, src_idx: int, dst_idx: int) -> bool:
        return self.peer_access_matrix.get(f"{src_idx}->{dst_idx}", False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cuda_available": self.cuda_available,
            "device_count": self.device_count,
            "devices": [d.to_dict() for d in self.devices],
            "peer_access_matrix": dict(self.peer_access_matrix),
            "total_usable_vram_bytes": self.total_usable_vram_bytes,
        }


def _query_nvidia_smi_pcie() -> Dict[int, Dict[str, Any]]:
    """Query PCIe link generation, width, and bus IDs via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,pcie.link.width.max",
        "--format=csv,noheader,nounits",
    ]
    info: Dict[int, Dict[str, Any]] = {}
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
    except Exception:
        return info

    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue

        def _int_or_none(val: str) -> Optional[int]:
            try:
                return int(val)
            except ValueError:
                return None

        info[idx] = {
            "pci_bus_id": parts[1],
            "pcie_gen_current": _int_or_none(parts[2]),
            "pcie_gen_max": _int_or_none(parts[3]),
            "pcie_width_current": _int_or_none(parts[4]),
            "pcie_width_max": _int_or_none(parts[5]),
        }
    return info


def probe_topology(
    reserve_margin_mb: int = 512,
    reserve_fraction: float = 0.05,
) -> MultiGPUTopology:
    """Probe all visible CUDA GPUs, their free VRAM, PCIe links, and P2P access.

    Args:
        reserve_margin_mb: Minimum VRAM (in MiB) to keep reserved per GPU.
        reserve_fraction: Fraction of total VRAM to keep reserved per GPU.
            The effective reserve margin is max(reserve_margin_mb * 1024^2,
            int(total_vram * reserve_fraction)).
    """
    try:
        import torch
    except ImportError:
        return MultiGPUTopology(cuda_available=False, device_count=0)

    if not torch.cuda.is_available():
        return MultiGPUTopology(cuda_available=False, device_count=0)

    count = torch.cuda.device_count()
    pcie_map = _query_nvidia_smi_pcie()
    devices: List[GPUDeviceTopology] = []
    min_reserve_bytes = max(0, int(reserve_margin_mb)) * 1024 * 1024

    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        except Exception:
            total_bytes = int(props.total_memory)
            free_bytes = max(0, total_bytes - int(torch.cuda.memory_allocated(idx)))

        used_bytes = max(0, total_bytes - free_bytes)
        frac_reserve = int(total_bytes * max(0.0, float(reserve_fraction)))
        reserve_bytes = max(min_reserve_bytes, frac_reserve)
        usable_bytes = max(0, free_bytes - reserve_bytes)

        pcie = pcie_map.get(idx, {})
        devices.append(
            GPUDeviceTopology(
                index=idx,
                name=props.name,
                total_vram_bytes=int(total_bytes),
                free_vram_bytes=int(free_bytes),
                used_vram_bytes=int(used_bytes),
                reserve_margin_bytes=int(reserve_bytes),
                usable_vram_bytes=int(usable_bytes),
                compute_capability=f"{props.major}.{props.minor}",
                pci_bus_id=str(pcie.get("pci_bus_id", "")),
                pcie_gen_current=pcie.get("pcie_gen_current"),
                pcie_gen_max=pcie.get("pcie_gen_max"),
                pcie_width_current=pcie.get("pcie_width_current"),
                pcie_width_max=pcie.get("pcie_width_max"),
            )
        )

    peer_matrix: Dict[str, bool] = {}
    for src in range(count):
        for dst in range(count):
            if src == dst:
                peer_matrix[f"{src}->{dst}"] = True
            else:
                try:
                    peer_matrix[f"{src}->{dst}"] = bool(
                        torch.cuda.can_device_access_peer(src, dst)
                    )
                except Exception:
                    peer_matrix[f"{src}->{dst}"] = False

    total_usable = sum(d.usable_vram_bytes for d in devices)
    return MultiGPUTopology(
        cuda_available=True,
        device_count=count,
        devices=devices,
        peer_access_matrix=peer_matrix,
        total_usable_vram_bytes=total_usable,
    )


def main() -> int:
    topo = probe_topology()
    assert topo.cuda_available, "Expected CUDA to be available on this host"
    assert topo.device_count >= 2, f"Expected >=2 GPUs, found {topo.device_count}"
    for dev in topo.devices:
        assert dev.total_vram_bytes > 0
        assert dev.free_vram_bytes > 0
        assert dev.reserve_margin_bytes > 0
        assert dev.usable_vram_bytes <= dev.free_vram_bytes
        print(
            f"GPU{dev.index}: {dev.name} | free={dev.free_vram_bytes // (1024**2)} MiB | "
            f"usable={dev.usable_vram_bytes // (1024**2)} MiB | "
            f"PCIe Gen{dev.pcie_gen_current}x{dev.pcie_width_current} ({dev.pci_bus_id})"
        )
    print(f"Peer 0->1: {topo.can_access_peer(0, 1)}, 1->0: {topo.can_access_peer(1, 0)}")
    print("ATLAS-205 TOPOLOGY PROBE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
