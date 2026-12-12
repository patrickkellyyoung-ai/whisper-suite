"""Validated hybrid plans executing through the existing transformer split engine."""
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from atlas.backends.torch_cuda_model import TorchCudaModel
from atlas.backends.torch_offload import OffloadPlan, SplitExecutor
from atlas.offload.hybrid_planner import HybridPlan


class PipelineRunner:
    """Re-home one loaded model and move residual activations at layer boundaries.

    The existing SplitExecutor preserves the model's reference attention/RoPE/
    FFN math. This runner validates the complete plan before any weight move and
    translates the hybrid planner's assignments into its execution contract.
    The loaded model is mutated; use this runner, not model.forward, afterwards.
    """

    def __init__(self, model: TorchCudaModel, plan: OffloadPlan | HybridPlan | Sequence[str]):
        if not isinstance(model, TorchCudaModel):
            raise TypeError("pipeline requires a loaded TorchCudaModel")
        count = len(model.module.layers)
        if isinstance(plan, HybridPlan):
            if not plan.valid():
                raise ValueError("hybrid placement plan is invalid")
            assignments = {}
            for device, layers in plan.assignments.items():
                for layer in layers:
                    if layer in assignments:
                        raise ValueError("hybrid plan assigns a layer more than once")
                    assignments[layer] = device
            if sorted(assignments) != list(range(count)):
                raise ValueError("hybrid plan must assign every model layer exactly once")
            placement = plan.placement
            if placement.embed_device is None or placement.head_device is None:
                raise ValueError("hybrid plan must assign embedding and output head")
            execution = OffloadPlan([assignments[i] for i in range(count)],
                                    embed_device=placement.embed_device, head_device=placement.head_device)
        elif isinstance(plan, OffloadPlan):
            execution = replace(plan, layer_devices=list(plan.layer_devices))
        else:
            if isinstance(plan, (str, bytes)):
                raise ValueError("pipeline layer devices must be a sequence")
            devices = list(plan)
            execution = OffloadPlan(devices, embed_device=devices[0] if devices else "cpu")
        if len(execution.layer_devices) != count:
            raise ValueError(f"pipeline plan has {len(execution.layer_devices)} layers; model has {count}")
        for device in [execution.embed_device, execution.head_device, execution.norm_device,
                       *execution.layer_devices]:
            if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:(0|[1-9]\d*)", device):
                raise ValueError(f"pipeline requires cpu or explicit cuda:N device, got {device!r}")
            if device.startswith("cuda:"):
                index = int(device.split(":")[1])
                if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                    raise ValueError(f"pipeline device is unavailable: {device}")
        self.plan = execution
        self._executor = SplitExecutor(model, execution)
        self._vocab_size = int(model.config["vocab_size"])

    def placements(self) -> dict[str, str]:
        return self._executor.placements()

    def _token_ids(self, token_ids: Sequence[int]) -> list[int]:
        ids = list(token_ids)
        if not ids:
            raise ValueError("pipeline prompt cannot be empty")
        if any(isinstance(token, bool) or not isinstance(token, int)
               or not 0 <= token < self._vocab_size for token in ids):
            raise ValueError("pipeline token IDs must be integers inside the model vocabulary")
        return ids

    def forward(self, token_ids: Sequence[int]) -> torch.Tensor:
        return self._executor.forward(self._token_ids(token_ids))

    def generate_greedy(self, prompt: Sequence[int], max_new_tokens: int) -> list[int]:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        ids = self._token_ids(prompt)
        if max_new_tokens == 0:
            return []
        output = []
        for _ in range(max_new_tokens):
            token = int(torch.argmax(self.forward(ids)[-1]).item())
            output.append(token)
            ids.append(token)
        return output


def main() -> int:
    import unittest

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parents[2] / "tests"), pattern="test_pipeline_runner.py",
    ))
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-404 PASS: real three-stage CUDA0/CUDA1/CPU transformer logits and greedy parity verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
