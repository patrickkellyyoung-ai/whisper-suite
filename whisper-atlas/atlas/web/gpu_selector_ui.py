"""SILICON-195: Dashboard Cross-GPU Adapter Selector & Telemetry Card.

Builds the adapter cards behind the ATLAS dashboard's GPU selector
from the universal router's live discovery (CUDA/HIP/Metal via
PyTorch, wgpu Vulkan/DX12/OpenGL/Metal adapters, CPU fallback), each
with vendor classification and a real telemetry probe (a timed
``vector_add`` executed on the device — capability is proven, not
claimed). Selection follows an explicit documented priority;
rendering produces escaped HTML (selector + telemetry cards) and a
JSON payload for dashboard fetch polling. Zero llama.cpp anywhere:
discovery goes solely through ``atlas.silicon.universal_router``.
"""
from __future__ import annotations

import html
import time
from dataclasses import dataclass, field

from atlas.silicon.universal_router import BackendInfo, SiliconBackend, discover_backends

_BACKEND_RANK = {"cuda": 0, "hip": 1, "metal": 2, "wgpu": 3, "cpu": 4}
_API_RANK = {"vulkan": 0, "metal": 1, "d3d12": 2, "opengl": 3}


def classify_vendor(device: str, backend_name: str = "") -> str:
    text = f"{backend_name} {device}".lower()
    if "nvidia" in text or "cuda" in text:
        return "NVIDIA"
    if "amd" in text or "radeon" in text or "hip" in text:
        return "AMD"
    if "intel" in text:
        return "Intel"
    if "apple" in text or "mps" in text or "metal" in text:
        return "Apple"
    if "microsoft" in text or "basic render" in text:
        return "Microsoft"
    if "cpu" in text:
        return "CPU"
    return "Unknown"


@dataclass
class AdapterCard:
    backend: str          # cuda | hip | metal | wgpu | cpu
    device: str
    api: str              # Vulkan | D3D12 | Metal | PyTorch | ...
    adapter_type: str = ""
    vendor: str = "Unknown"
    probe_ok: bool = False
    probe_ms: float | None = None
    checksum: float | None = None
    error: str | None = None

    @property
    def card_id(self) -> str:
        return f"{self.backend}:{self.api}:{self.device}"

    def rank(self) -> tuple[int, int]:
        return (_BACKEND_RANK.get(self.backend, 99),
                _API_RANK.get(self.api.lower(), 99))

    def to_dict(self) -> dict:
        return {
            "id": self.card_id,
            "backend": self.backend,
            "device": self.device,
            "api": self.api,
            "vendor": self.vendor,
            "adapter_type": self.adapter_type,
            "probe_ok": self.probe_ok,
            "probe_ms": self.probe_ms,
            "checksum": self.checksum,
            "error": self.error,
        }


def _probe(backend: SiliconBackend) -> tuple[bool, float | None, float | None, str | None]:
    left = [1.0, 2.0, 3.0, 4.0]
    right = [10.0, 20.0, 30.0, 40.0]
    start = time.perf_counter()
    try:
        out = backend.vector_add(left, right)
        elapsed = (time.perf_counter() - start) * 1000.0
        checksum = float(sum(out))
        expected = float(sum(a + b for a, b in zip(left, right)))
        if abs(checksum - expected) > 1e-3:
            return False, elapsed, checksum, f"probe mismatch: {checksum} != {expected}"
        return True, elapsed, checksum, None
    except Exception as exc:  # noqa: BLE001 - probe result is telemetry, not a crash
        return False, (time.perf_counter() - start) * 1000.0, None, \
            f"{type(exc).__name__}: {exc}"


def discover_cards(*, probe: bool = True) -> tuple[list[AdapterCard], tuple[str, ...]]:
    """Live adapter cards from router discovery (+ probe telemetry)."""
    discovery = discover_backends()
    cards: list[AdapterCard] = []
    for backend in discovery.backends:
        info = backend.info
        card = AdapterCard(
            backend=info.name,
            device=info.device,
            api=info.api,
            adapter_type=info.adapter_type,
            vendor=classify_vendor(info.device, info.name),
        )
        if probe:
            ok, ms, checksum, error = _probe(backend)
        else:
            ok, ms, checksum, error = True, None, None, None
        card.probe_ok = ok
        card.probe_ms = round(ms, 3) if ms is not None else None
        card.checksum = checksum
        card.error = error
        cards.append(card)
    cards.sort(key=lambda c: c.rank())
    return cards, discovery.errors


def select_adapter(cards: list[AdapterCard], *, preferred_vendor: str | None = None,
                   preferred_backend: str | None = None) -> AdapterCard | None:
    """Pick the best card: exact vendor+backend, then vendor, then backend
    priority order (cuda > hip > metal > wgpu/Vulkan > DX12 > OpenGL > cpu),
    skipping cards whose probe failed when any passing card exists."""
    if not cards:
        return None
    usable = [c for c in cards if c.probe_ok] or list(cards)

    def norm(value: str | None) -> str:
        return (value or "").strip().lower()

    if preferred_vendor and preferred_backend:
        exact = [c for c in usable
                 if norm(c.vendor) == norm(preferred_vendor)
                 and norm(c.backend) == norm(preferred_backend)]
        if exact:
            return sorted(exact, key=lambda c: c.rank())[0]
    if preferred_vendor:
        by_vendor = [c for c in usable if norm(c.vendor) == norm(preferred_vendor)]
        if by_vendor:
            return sorted(by_vendor, key=lambda c: c.rank())[0]
    if preferred_backend:
        by_backend = [c for c in usable if norm(c.backend) == norm(preferred_backend)]
        if by_backend:
            return sorted(by_backend, key=lambda c: c.rank())[0]
    return sorted(usable, key=lambda c: c.rank())[0]


def cards_to_json(cards: list[AdapterCard]) -> list[dict]:
    return [c.to_dict() for c in cards]


def render_selector_html(cards: list[AdapterCard],
                         selected: AdapterCard | None = None) -> str:
    """Escaped <select> of adapters with the selected one marked."""
    options = []
    for card in cards:
        mark = " selected" if selected is not None and card.card_id == selected.card_id else ""
        label = f"{card.device} ({card.vendor} · {card.backend}/{card.api})"
        options.append(
            f'<option value="{html.escape(card.card_id, quote=True)}"{mark}>'
            f"{html.escape(label)}</option>")
    return '<select id="gpu-adapter-selector" class="gpu-selector">' \
        + "".join(options) + "</select>"


def render_telemetry_card(card: AdapterCard) -> str:
    status = "OK" if card.probe_ok else "FAIL"
    probe = (f'{card.probe_ms} ms · checksum {card.checksum}'
             if card.probe_ms is not None else "not probed")
    error = f'<div class="gpu-error">{html.escape(card.error)}</div>' if card.error else ""
    return (
        f'<article class="gpu-card" data-backend="{html.escape(card.backend, quote=True)}">'
        f"<h3>{html.escape(card.device)}</h3>"
        f"<dl>"
        f"<dt>Vendor</dt><dd>{html.escape(card.vendor)}</dd>"
        f"<dt>Backend</dt><dd>{html.escape(card.backend)} / {html.escape(card.api)}</dd>"
        f"<dt>Type</dt><dd>{html.escape(card.adapter_type or '-')}</dd>"
        f"<dt>Probe</dt><dd>{status} · {html.escape(probe)}</dd>"
        f"</dl>{error}</article>"
    )


def render_dashboard_html(cards: list[AdapterCard],
                          selected: AdapterCard | None = None) -> str:
    """Full selector + telemetry grid fragment (self-contained styles)."""
    selector = render_selector_html(cards, selected)
    grid = "".join(render_telemetry_card(c) for c in cards)
    return (
        '<section class="gpu-dashboard">'
        "<style>"
        ".gpu-dashboard{font-family:system-ui,sans-serif}"
        ".gpu-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}"
        ".gpu-card{border:1px solid #8886;border-radius:8px;padding:10px}"
        ".gpu-card dt{font-weight:600}.gpu-error{color:#b00}"
        "</style>"
        f"{selector}"
        f'<div class="gpu-grid">{grid}</div>'
        "</section>"
    )


__all__ = [
    "AdapterCard", "classify_vendor", "discover_cards", "select_adapter",
    "cards_to_json", "render_selector_html", "render_telemetry_card",
    "render_dashboard_html",
]
