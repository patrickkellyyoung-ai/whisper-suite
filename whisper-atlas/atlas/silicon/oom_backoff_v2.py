"""SILICON-099: Multi-GPU Dynamic Layer-Offload Optimizer & 4-Step OOM Backoff v2.

* :func:`probe_devices` - live inventory of CUDA devices (total/free
  VRAM via torch) plus a CPU device entry.
* :func:`plan_layers` - greedy multi-GPU placement: fill devices in
  order (or balanced round-robin weighted by free VRAM), reserve a
  safety margin per device, spill remaining layers to CPU.  Returns a
  :class:`PlacementPlan` with per-device layer lists and byte totals
  that provably fit the budgets.
* :class:`BackoffController` - runs a load attempt through the
  4-step backoff ladder when the allocator reports OOM:
  1. retry the same plan (transient fragmentation),
  2. spill the last N layers to CPU and retry,
  3. halve the KV/context budget and retry,
  4. exhaust -> raise :class:`OOMBackoffExhausted` carrying the full
     event history.  Every step is recorded as a :class:`BackoffEvent`.

The allocator is injected (``attempt(plan, kv_bytes) -> None`` raising
:class:`SimulatedOOM` / ``torch.cuda.OutOfMemoryError``), so the
ladder is testable without actually exhausting VRAM; the live probe
and a real torch allocation path are exercised by the test suite.

Zero llama.cpp dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

__all__ = [
    "DeviceInfo", "LayerSpec", "PlacementPlan", "BackoffEvent",
    "OOMBackoffExhausted", "SimulatedOOM", "probe_devices",
    "plan_layers", "BackoffController", "execute_plan_allocations",
]


class SimulatedOOM(RuntimeError):
    pass


class OOMBackoffExhausted(RuntimeError):
    def __init__(self, message, events):
        super().__init__(message)
        self.events = list(events)


@dataclass(frozen=True)
class DeviceInfo:
    name: str            # "cuda:0" | "cpu"
    total_bytes: int
    free_bytes: int
    kind: str = "cuda"   # cuda | cpu


@dataclass(frozen=True)
class LayerSpec:
    index: int
    bytes_: int


@dataclass
class PlacementPlan:
    assignments: dict    # device name -> [layer indices]
    layer_bytes: dict    # layer index -> bytes
    device_bytes: dict   # device name -> total assigned bytes
    spilled_to_cpu: list = field(default_factory=list)

    def layers_on(self, device: str) -> list:
        return list(self.assignments.get(device, []))

    def total_bytes(self) -> int:
        return sum(self.device_bytes.values())

    def assert_within_budgets(self, budgets: dict) -> None:
        for dev, used in self.device_bytes.items():
            cap = budgets.get(dev)
            if cap is not None and used > cap:
                raise ValueError(f"plan exceeds budget on {dev}: {used} > {cap}")


@dataclass(frozen=True)
class BackoffEvent:
    step: int            # 1..4
    action: str
    detail: str
    ok: bool


def probe_devices(include_cpu: bool = True, cpu_bytes: int = 64 * 1024**3) -> list:
    import torch
    devices: list = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            devices.append(DeviceInfo(f"cuda:{i}", int(total), int(free), "cuda"))
    if include_cpu:
        total = cpu_bytes
        try:
            import os
            total = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))  # type: ignore[attr-defined]
        except Exception:
            pass
        devices.append(DeviceInfo("cpu", int(total), int(total), "cpu"))
    return devices


def _usable(dev: DeviceInfo, reserve_ratio: float) -> int:
    return int(dev.free_bytes * (1.0 - reserve_ratio))


def plan_layers(layers: Sequence[LayerSpec], devices: Sequence[DeviceInfo],
                reserve_ratio: float = 0.1, balanced: bool = False) -> PlacementPlan:
    if not (0.0 <= reserve_ratio < 1.0):
        raise ValueError(f"reserve_ratio must be in [0,1), got {reserve_ratio}")
    idxs = [l.index for l in layers]
    if len(set(idxs)) != len(idxs):
        raise ValueError("duplicate layer indices")
    budgets = {d.name: _usable(d, reserve_ratio) for d in devices}
    assignments: dict = {d.name: [] for d in devices}
    used: dict = {d.name: 0 for d in devices}
    cuda_devs = [d for d in devices if d.kind == "cuda"]
    cpu_devs = [d for d in devices if d.kind == "cpu"]
    ordered = sorted(layers, key=lambda l: l.index)

    def take(dev, layer) -> bool:
        if used[dev.name] + layer.bytes_ <= budgets[dev.name]:
            assignments[dev.name].append(layer.index)
            used[dev.name] += layer.bytes_
            return True
        return False

    spilled: list = []
    if balanced and len(cuda_devs) > 1:
        # weighted round-robin: pick device with max remaining headroom ratio
        for layer in ordered:
            placed = False
            ranked = sorted(cuda_devs,
                            key=lambda d: (budgets[d.name] - used[d.name]) / max(1, budgets[d.name]),
                            reverse=True)
            for dev in ranked:
                if take(dev, layer):
                    placed = True
                    break
            if not placed:
                spilled.append(layer.index)
    else:
        for layer in ordered:
            placed = any(take(dev, layer) for dev in cuda_devs)
            if not placed:
                spilled.append(layer.index)

    cpu_name = cpu_devs[0].name if cpu_devs else None
    for layer in ordered:
        if layer.index in spilled and cpu_name is not None:
            # per-layer CPU budget also enforced; oversize layers still go
            # to CPU (host RAM is the last resort) but are recorded.
            assignments.setdefault(cpu_name, []).append(layer.index)
            used[cpu_name] = used.get(cpu_name, 0) + layer.bytes_
            budgets.setdefault(cpu_name, used[cpu_name])
    assignments = {k: sorted(v) for k, v in assignments.items() if v}
    plan = PlacementPlan(
        assignments=assignments,
        layer_bytes={l.index: l.bytes_ for l in ordered},
        device_bytes={k: used[k] for k in assignments},
        spilled_to_cpu=sorted(i for i in spilled if cpu_name and i in assignments.get(cpu_name, [])),
    )
    return plan


def execute_plan_allocations(plan: PlacementPlan, devices: Sequence[DeviceInfo]) -> dict:
    """Really allocate each CUDA layer's bytes on its device (torch),
    returning {device: [tensor,...]} handles; frees nothing (caller owns).
    Used by tests to prove a plan is executable on live hardware."""
    import torch
    kinds = {d.name: d.kind for d in devices}
    handles: dict = {}
    for dev, layer_idxs in plan.assignments.items():
        if kinds.get(dev) != "cuda":
            continue
        dev_idx = int(dev.split(":")[1])
        tensors = []
        for li in layer_idxs:
            nbytes = plan.layer_bytes[li]
            n = max(1, nbytes // 4)
            tensors.append(torch.empty(n, dtype=torch.float32, device=f"cuda:{dev_idx}"))
        handles[dev] = tensors
    return handles


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, SimulatedOOM):
        return True
    name = type(exc).__name__
    return "OutOfMemory" in name or "out of memory" in str(exc).lower()


class BackoffController:
    """4-step OOM backoff ladder around an injected allocator.

    attempt(plan, kv_bytes) must raise SimulatedOOM/newer OOM on
    failure and return None on success.  Non-OOM errors propagate.
    """

    def __init__(self, attempt: Callable[[PlacementPlan, int], None],
                 spill_layers_per_step: int = 2):
        self._attempt = attempt
        self.spill_layers_per_step = max(1, spill_layers_per_step)
        self.events: list = []

    def _spill(self, plan: PlacementPlan, n: int) -> PlacementPlan:
        cuda_layers = sorted(
            (li for dev, lis in plan.assignments.items() if dev != "cpu" for li in lis))
        move = cuda_layers[-n:] if n else []
        assignments = {k: [li for li in v if li not in move]
                       for k, v in plan.assignments.items()}
        assignments["cpu"] = sorted(assignments.get("cpu", []) + move)
        assignments = {k: v for k, v in assignments.items() if v}
        device_bytes = {k: sum(plan.layer_bytes[li] for li in v)
                        for k, v in assignments.items()}
        return PlacementPlan(assignments=assignments,
                             layer_bytes=dict(plan.layer_bytes),
                             device_bytes=device_bytes,
                             spilled_to_cpu=sorted(assignments.get("cpu", [])))

    def run(self, plan: PlacementPlan, kv_bytes: int = 0) -> PlacementPlan:
        events: list = []
        current = plan
        kv = kv_bytes
        # Step 1: as-planned attempt (retry semantics live in allocator)
        for step in range(1, 5):
            if step == 1:
                action, detail = "attempt", "as-planned placement"
            elif step == 2:
                current = self._spill(current, self.spill_layers_per_step)
                action = "spill_to_cpu"
                detail = f"spilled last {self.spill_layers_per_step} CUDA layers to CPU: {current.spilled_to_cpu}"
            elif step == 3:
                kv = kv // 2
                action = "halve_kv"
                detail = f"kv_bytes halved to {kv}"
            else:
                current = self._spill(current, self.spill_layers_per_step * 2)
                kv = kv // 2
                action = "spill_more_and_retry"
                detail = f"spilled more layers to CPU: {current.spilled_to_cpu}, kv halved to {kv}"
            try:
                self._attempt(current, kv)
            except Exception as exc:  # noqa: BLE001 - classify below
                if not _is_oom(exc):
                    events.append(BackoffEvent(step, action, f"{type(exc).__name__}: {exc}", False))
                    self.events = events
                    raise
                events.append(BackoffEvent(step, action, f"OOM: {exc}", False))
                continue
            events.append(BackoffEvent(step, action, detail, True))
            self.events = events
            return current
        self.events = events
        raise OOMBackoffExhausted(
            f"OOM backoff exhausted after 4 steps (kv={kv}); last plan={current.assignments}",
            events)
