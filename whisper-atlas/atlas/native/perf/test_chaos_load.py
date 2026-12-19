"""ATLAS3-159 chaos-load harness: eight clients, random cancels, live model swaps.

Exercises the real ``CancellationToken`` and ``NativeHotSwap`` lease/VRAM
manager under synchronized multi-client decode traffic. Each model carries a
deterministic CPU tensor, and every emitted token is checked against an
independent reference loop so concurrency metrics cannot mask numeric drift.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cancellation import CancelledError, CancellationToken  # noqa: E402
from atlas.native.runtime.native_hotswap import (  # noqa: E402
    NativeHotSwap, NativeModel, SimulatedVramAllocator,
)

PASS_TOKEN = "ATLAS3_159_R2_OK"


class ChaosLoadError(RuntimeError):
    """Invalid chaos configuration or failed invariant under load."""


@dataclass(frozen=True)
class ChaosConfig:
    clients: int = 8
    requests_per_client: int = 12
    swaps: int = 5
    cancel_rate: float = 0.30
    tokens_per_request: int = 24
    hidden_size: int = 32
    step_delay_s: float = 0.0005
    seed: int = 159

    def validate(self) -> None:
        if self.clients != 8:
            raise ChaosLoadError("ATLAS3-159 chaos acceptance requires exactly 8 clients")
        for name in ("requests_per_client", "swaps", "tokens_per_request", "hidden_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ChaosLoadError(f"{name} must be a positive integer")
        if self.hidden_size < 8:
            raise ChaosLoadError("hidden_size must be at least 8 for stable toy decode")
        if self.hidden_size % 8:
            raise ChaosLoadError("hidden_size must be divisible by 8")
        if isinstance(self.cancel_rate, bool) or not isinstance(self.cancel_rate, (int, float)) \
                or not 0.0 <= self.cancel_rate <= 0.9:
            raise ChaosLoadError("cancel_rate must be between 0 and 0.9")
        if self.swaps > 50:
            raise ChaosLoadError("swaps must not exceed 50 model generations")
        if isinstance(self.step_delay_s, bool) or not isinstance(self.step_delay_s, (int, float)) \
                or not 0 <= self.step_delay_s <= 0.05:
            raise ChaosLoadError("step_delay_s must be between 0 and 0.05")


@dataclass(frozen=True)
class ModelPayload:
    label: str
    weights: torch.Tensor
    generation: int


def _loader(generation: int, hidden_size: int, block_bytes: int):
    label = f"atlas-native-{generation:02d}"

    def load(requested: str, allocator: SimulatedVramAllocator) -> NativeModel:
        if requested != label:
            raise ValueError(f"unexpected model label {requested}")
        generator = torch.Generator(device="cpu").manual_seed(159000 + generation)
        weights = torch.randn(hidden_size, hidden_size, generator=generator) / (hidden_size ** 0.5)
        weights = weights + torch.eye(hidden_size) * 0.25
        block = allocator.alloc(block_bytes, tag="native-model-weights", label=label)
        return NativeModel(label, ModelPayload(label, weights, generation), (block,))

    return label, load


def _decode(payload: ModelPayload, request_seed: int, steps: int, token: CancellationToken | None,
            step_delay_s: float) -> list[int]:
    generator = torch.Generator(device="cpu").manual_seed(request_seed)
    state = torch.randn(payload.weights.shape[0], generator=generator) * 0.2
    output = []
    for _ in range(steps):
        if token is not None:
            token.check()
        logits = torch.tanh(state @ payload.weights)
        token_id = int(torch.argmax(logits).item())
        output.append(token_id)
        state = logits
        if step_delay_s:
            time.sleep(step_delay_s)
    return output


def run_chaos(config: ChaosConfig = ChaosConfig()) -> dict:
    """Run 8 concurrent clients while cancellation and hotswap traffic overlap."""
    config.validate()
    model_block_bytes = config.hidden_size * config.hidden_size * 4 + 4096
    allocator = SimulatedVramAllocator(model_block_bytes * (config.swaps + 2))
    manager = NativeHotSwap(allocator)
    label, load = _loader(0, config.hidden_size, model_block_bytes)
    manager.load_initial(label, load)
    barrier = threading.Barrier(config.clients + 1)
    lock = threading.Lock()
    records: list[dict] = []
    failures: list[str] = []
    started = time.perf_counter()

    def client(client_index: int) -> None:
        rng = random.Random(config.seed * 100 + client_index)
        local = []
        try:
            barrier.wait(timeout=5)
            for request_index in range(config.requests_per_client):
                request_id = f"client-{client_index:02d}-request-{request_index:03d}"
                request_seed = config.seed * 100_000 + client_index * 1_000 + request_index
                token = CancellationToken(session_id=request_id)
                cancellation_target = None
                if rng.random() < config.cancel_rate:
                    cancellation_target = rng.randint(1, config.tokens_per_request - 1) \
                        if config.tokens_per_request > 1 else 1
                began = time.perf_counter()
                outcome = "completed"
                generated: list[int] = []
                model_label = ""
                try:
                    with manager.acquire() as payload:
                        model_label = payload.label
                        generator = torch.Generator(device="cpu").manual_seed(request_seed)
                        state = torch.randn(payload.weights.shape[0], generator=generator) * 0.2
                        for step in range(config.tokens_per_request):
                            if cancellation_target is not None and step == cancellation_target:
                                token.cancel("random-chaos-cancel")
                            token.check()
                            logits = torch.tanh(state @ payload.weights)
                            generated.append(int(torch.argmax(logits).item()))
                            state = logits
                            if config.step_delay_s:
                                time.sleep(config.step_delay_s)
                except CancelledError:
                    outcome = "cancelled"
                except Exception as exc:  # preserve every worker failure for the report
                    outcome = "failed"
                    local.append({"request_id": request_id, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                expected = _decode(ModelPayload(model_label, _weights_for(model_label, config.hidden_size),
                                                int(model_label[-2:])),
                                   request_seed, len(generated), None, 0.0)
                correct = generated == expected
                local.append({"request_id": request_id, "model": model_label,
                              "status": outcome, "tokens": len(generated),
                              "numeric_match": correct,
                              "latency_ms": (time.perf_counter() - began) * 1000})
                if not correct:
                    local[-1]["error"] = "generated tokens diverged from model-snapshot reference"
            with lock:
                records.extend(local)
                failures.extend(f"{item['request_id']}: {item['error']}" for item in local if "error" in item)
        except Exception as exc:
            with lock:
                failures.append(f"client-{client_index}: {type(exc).__name__}: {exc}")

    try:
        with ThreadPoolExecutor(max_workers=config.clients, thread_name_prefix="atlas-chaos-client") as pool:
            futures = [pool.submit(client, i) for i in range(config.clients)]
            barrier.wait(timeout=5)
            swaps = []
            for generation in range(1, config.swaps + 1):
                time.sleep(max(config.step_delay_s * 8, 0.008))
                next_label, next_loader = _loader(generation, config.hidden_size, model_block_bytes)
                swaps.append(manager.hot_swap(next_label, next_loader))
            for future in as_completed(futures, timeout=30):
                future.result()
    finally:
        manager.shutdown()

    elapsed = time.perf_counter() - started
    if not allocator.is_clean():
        raise ChaosLoadError(f"VRAM allocations leaked after shutdown: {allocator.stats()}")
    if failures:
        raise ChaosLoadError("chaos worker/numeric failures: " + "; ".join(failures[:8]))
    expected_requests = config.clients * config.requests_per_client
    if len(records) != expected_requests:
        raise ChaosLoadError(f"recorded {len(records)} requests; expected {expected_requests}")
    counts = Counter(item["status"] for item in records)
    if counts["failed"] or counts["completed"] + counts["cancelled"] != expected_requests:
        raise ChaosLoadError(f"unexpected request outcomes: {dict(counts)}")
    if not all(item["numeric_match"] for item in records):
        raise ChaosLoadError("one or more token traces failed numerical parity")
    if len(swaps) != config.swaps or not all(result.success for result in swaps):
        raise ChaosLoadError("a model hot-swap failed")
    if sum(item["tokens"] for item in records if item["status"] == "cancelled") == 0 and config.cancel_rate > 0:
        raise ChaosLoadError("random cancellation run produced no partially decoded requests")
    latencies = [item["latency_ms"] for item in records]
    return {"ok": True, "clients": config.clients, "requests": len(records),
            "completed": counts["completed"], "cancelled": counts["cancelled"],
            "swaps": len(swaps), "successful_swaps": sum(result.success for result in swaps),
            "model_snapshots": dict(Counter(item["model"] for item in records)),
            "numeric_matches": sum(item["numeric_match"] for item in records),
            "generated_tokens": sum(item["tokens"] for item in records),
            "elapsed_s": round(elapsed, 4),
            "latency_ms": {"min": round(min(latencies), 3), "mean": round(statistics.mean(latencies), 3),
                           "p95": round(sorted(latencies)[int((len(latencies) - 1) * .95)], 3),
                           "max": round(max(latencies), 3)},
            "vram_after_shutdown": allocator.stats(), "manager_stats": manager.stats(),
            "seed": config.seed}


def _weights_for(label: str, hidden_size: int) -> torch.Tensor:
    generation = int(label[-2:])
    generator = torch.Generator(device="cpu").manual_seed(159000 + generation)
    return torch.randn(hidden_size, hidden_size, generator=generator) / (hidden_size ** 0.5) \
        + torch.eye(hidden_size) * 0.25


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--requests-per-client", type=int, default=12)
    parser.add_argument("--swaps", type=int, default=5)
    parser.add_argument("--cancel-rate", type=float, default=0.30)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        report = run_chaos(ChaosConfig(clients=args.clients, requests_per_client=args.requests_per_client,
                                       swaps=args.swaps, cancel_rate=args.cancel_rate,
                                       tokens_per_request=args.tokens))
    except (ChaosLoadError, RuntimeError, ValueError) as exc:
        print(f"ATLAS3-159 chaos load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
