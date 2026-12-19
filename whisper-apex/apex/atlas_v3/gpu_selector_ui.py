"""Multi-GPU device selector (NVIDIA RTX vs Intel Vulkan) for APEX Studio (APEX2-084-R2).

Discovers render devices from two sources:
  * ``nvidia-smi`` CSV output -> NVIDIA RTX cards driven through CUDA.
  * ``vulkaninfo --summary`` output -> any Vulkan device (e.g. Intel iGPU / Arc)
    that is not already reported as an NVIDIA CUDA device.

The selector keeps exactly one active device id, refuses to select devices that
are unavailable, and can fall back to the first usable device when the persisted
choice disappears (driver update, eGPU unplugged, ...).  The ATLAS v3 backend
consumes ``request_payload()`` which carries the device id, vendor and backend.

UI helpers (``render_css`` / ``render_js`` / ``render_component``) render a
self-contained dropdown widget.  All device labels are HTML-escaped.
"""

from __future__ import annotations

import html
import subprocess
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

TOKEN = "APEX2-084-R2_OK"

NVIDIA_SMI_QUERY = "index,name,memory.total"
_UNAVAILABLE = {"[N/A]", "[Not Supported]", "N/A", ""}

BACKEND_BY_VENDOR = {
    "nvidia": "CUDA",
    "intel": "Intel Vulkan",
    "amd": "AMD Vulkan",
    "other": "Vulkan",
}


class SelectorError(Exception):
    """Raised for invalid selection operations or unreadable tool output."""


@dataclass(frozen=True)
class GpuDevice:
    device_id: str
    name: str
    vendor: str        # "nvidia" | "intel" | "amd" | "other"
    backend: str       # "CUDA" | "Intel Vulkan" | ...
    vram_mib: Optional[float] = None
    available: bool = True
    reason: str = ""

    @property
    def display_label(self) -> str:
        vram = f" ({int(self.vram_mib)} MiB)" if self.vram_mib else ""
        suffix = "" if self.available else f" - unavailable: {self.reason}"
        return f"{self.name}{vram} [{self.backend}]{suffix}"


Runner = Callable[[List[str]], str]


def _default_runner(argv: List[str]) -> str:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except FileNotFoundError as exc:
        raise SelectorError(f"{argv[0]} is not installed or not on PATH") from exc
    if proc.returncode != 0:
        raise SelectorError(f"{argv[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _vendor_from_name(name: str) -> str:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low:
        return "nvidia"
    if "intel" in low:
        return "intel"
    if "amd" in low or "radeon" in low:
        return "amd"
    return "other"


def parse_nvidia_smi(text: str) -> List[GpuDevice]:
    """Parse ``index,name,memory.total`` CSV into available NVIDIA devices."""
    devices: List[GpuDevice] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise SelectorError(f"expected 3 nvidia-smi fields, got {len(parts)}: {line!r}")
        try:
            idx = int(parts[0])
        except ValueError as exc:
            raise SelectorError(f"invalid GPU index: {parts[0]!r}") from exc
        name = parts[1]
        if not name:
            raise SelectorError(f"missing GPU name: {line!r}")
        vram: Optional[float] = None
        raw_mem = parts[2].strip()
        if raw_mem not in _UNAVAILABLE:
            try:
                vram = float(raw_mem)
            except ValueError as exc:
                raise SelectorError(f"invalid memory field: {parts[2]!r}") from exc
        devices.append(GpuDevice(
            device_id=f"cuda:{idx}",
            name=name,
            vendor=_vendor_from_name(name) if _vendor_from_name(name) == "nvidia" else "nvidia",
            backend="CUDA",
            vram_mib=vram,
            available=True,
        ))
    return devices


def parse_vulkaninfo(text: str) -> List[GpuDevice]:
    """Parse ``vulkaninfo --summary`` output for GPU devices (``deviceName``)."""
    devices: List[GpuDevice] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("deviceName"):
            continue
        _, sep, value = stripped.partition("=")
        if not sep:
            continue
        name = value.strip()
        if not name:
            continue
        vendor = _vendor_from_name(name)
        idx = len(devices)
        devices.append(GpuDevice(
            device_id=f"vulkan:{idx}",
            name=name,
            vendor=vendor,
            backend=BACKEND_BY_VENDOR.get(vendor, "Vulkan"),
            vram_mib=None,
            available=True,
        ))
    return devices


def discover_devices(
    nvidia_runner: Optional[Runner] = None,
    vulkan_runner: Optional[Runner] = None,
) -> List[GpuDevice]:
    """Discover devices from both backends; a missing tool is not fatal."""
    devices: List[GpuDevice] = []
    nvidia_error = ""
    try:
        text = (nvidia_runner or _default_runner)(
            ["nvidia-smi", f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"]
        )
        devices.extend(parse_nvidia_smi(text))
    except SelectorError as exc:
        nvidia_error = str(exc)

    cuda_names = {d.name.lower() for d in devices}
    try:
        text = (vulkan_runner or _default_runner)(["vulkaninfo", "--summary"])
        for dev in parse_vulkaninfo(text):
            # NVIDIA cards already surfaced via CUDA should not appear twice.
            if dev.vendor == "nvidia" and dev.name.lower() in cuda_names:
                continue
            devices.append(dev)
    except SelectorError:
        pass

    if not devices and nvidia_error:
        # Nothing anywhere: surface an explicit unavailable placeholder so the
        # UI can explain the situation rather than showing an empty box.
        devices.append(GpuDevice(
            device_id="none",
            name="No GPU detected",
            vendor="other",
            backend="none",
            available=False,
            reason=nvidia_error,
        ))
    return devices


class GpuSelector:
    """Single-active-device selector with persistence-safe fallback."""

    def __init__(self, devices: Sequence[GpuDevice], preferred_id: Optional[str] = None):
        if not devices:
            raise SelectorError("device list cannot be empty")
        ids = [d.device_id for d in devices]
        if len(set(ids)) != len(ids):
            raise SelectorError("duplicate device ids in device list")
        self.devices: List[GpuDevice] = list(devices)
        self.selected_id: Optional[str] = None
        if preferred_id is not None:
            for d in self.devices:
                if d.device_id == preferred_id and d.available:
                    self.selected_id = preferred_id
                    break
        if self.selected_id is None:
            first = next((d for d in self.devices if d.available), None)
            self.selected_id = first.device_id if first else None

    def get(self, device_id: str) -> GpuDevice:
        for d in self.devices:
            if d.device_id == device_id:
                return d
        raise SelectorError(f"unknown device id: {device_id!r}")

    def select(self, device_id: str) -> GpuDevice:
        dev = self.get(device_id)
        if not dev.available:
            raise SelectorError(f"device {device_id!r} is unavailable: {dev.reason or 'disabled'}")
        self.selected_id = device_id
        return dev

    @property
    def selected(self) -> Optional[GpuDevice]:
        if self.selected_id is None:
            return None
        return self.get(self.selected_id)

    def available_devices(self) -> List[GpuDevice]:
        return [d for d in self.devices if d.available]

    def request_payload(self) -> Dict[str, object]:
        """Payload sent to ATLAS v3 to pin a load to the selected device."""
        dev = self.selected
        if dev is None:
            raise SelectorError("no selectable device is available")
        return {
            "device_id": dev.device_id,
            "vendor": dev.vendor,
            "backend": dev.backend,
            "vram_mib": dev.vram_mib,
        }


def render_css() -> str:
    return (
        ".gpu-selector{display:flex;flex-direction:column;gap:4px;font:13px sans-serif;}"
        ".gpu-selector select{padding:6px 8px;border-radius:6px;background:#1b1f27;color:#e6e9ef;}"
        ".gpu-selector option[disabled]{color:#6b7280;}"
        ".gpu-selector .gpu-empty{color:#9ca3af;font-style:italic;}"
    )


def render_js() -> str:
    return (
        "(function(){"
        "document.querySelectorAll('.gpu-selector select').forEach(function(sel){"
        "sel.addEventListener('change',function(){"
        "var ev=new CustomEvent('gpu-device-change',{detail:{deviceId:sel.value,backend:sel.selectedOptions[0]?.dataset.backend||''}});"
        "sel.dispatchEvent(ev);});});"
        "})();"
    )


def render_component(selector: GpuSelector) -> str:
    """Render the select element; disabled options carry their reason."""
    if not hasattr(selector, "devices"):
        raise SelectorError("render_component expects a GpuSelector")
    if not selector.available_devices():
        return (
            '<div class="gpu-selector" data-empty="true">'
            '<span class="gpu-empty">No GPU backend available</span></div>'
        )
    options = []
    for dev in selector.devices:
        label = html.escape(dev.display_label, quote=True)
        disabled = "" if dev.available else " disabled"
        selected = " selected" if dev.device_id == selector.selected_id else ""
        options.append(
            f'<option value="{html.escape(dev.device_id, quote=True)}" '
            f'data-backend="{html.escape(dev.backend, quote=True)}"{disabled}{selected}>'
            f"{label}</option>"
        )
    return (
        '<div class="gpu-selector">'
        '<label for="gpu-device-select">Compute device</label>'
        '<select id="gpu-device-select" name="gpu_device">'
        + "".join(options)
        + "</select></div>"
    )


def build_ui(nvidia_runner: Optional[Runner] = None,
             vulkan_runner: Optional[Runner] = None,
             preferred_id: Optional[str] = None) -> str:
    devices = discover_devices(nvidia_runner, vulkan_runner)
    selector = GpuSelector(devices, preferred_id=preferred_id)
    return render_component(selector)


def main() -> int:
    smi = "0, NVIDIA GeForce RTX 4070, 12288\n"
    vk = "GPU0:\n\tdeviceName = Intel(R) Iris(R) Xe Graphics\n\tdeviceType = IntegratedGpu\n"
    devices = discover_devices(
        lambda argv: smi, lambda argv: vk,
    )
    selector = GpuSelector(devices)
    assert [d.device_id for d in devices] == ["cuda:0", "vulkan:0"], devices
    assert selector.selected.device_id == "cuda:0"
    assert selector.request_payload()["backend"] == "CUDA"
    selector.select("vulkan:0")
    assert selector.request_payload()["vendor"] == "intel"
    html_out = render_component(selector)
    assert 'value="vulkan:0" data-backend="Intel Vulkan" selected' in html_out
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
