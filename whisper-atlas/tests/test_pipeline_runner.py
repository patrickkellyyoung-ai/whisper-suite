import copy
import unittest
from pathlib import Path

import torch

from atlas.backends.torch_cuda_model import TorchCudaModel
from atlas.backends.torch_offload import OffloadPlan, layer_byte_sizes
from atlas.memory.placement import LayerCost
from atlas.offload.hybrid_planner import GpuBudget, plan_hybrid_offload
from atlas.offload.pipeline_runner import PipelineRunner
from atlas.sources.factory import open_tensor_source

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "requires two real CUDA devices")
class PipelineRunnerTests(unittest.TestCase):
    def setUp(self):
        self.source = open_tensor_source(ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors")
        self.model = TorchCudaModel.from_source(self.source, device="cuda:0")
        self.model.module.layers.append(copy.deepcopy(self.model.module.layers[0]))
        self.model.config["num_hidden_layers"] = 3
        self.prompt = [1, 7, 3, 9, 11]
        self.baseline = self.model.forward(self.prompt).cpu()
        self.tokens = self.model.generate_greedy(self.prompt, 4)

    def tearDown(self):
        del self.model
        self.source.close()
        torch.cuda.empty_cache()

    def _check(self, runner):
        logits = runner.forward(self.prompt).cpu()
        error = float((logits - self.baseline).abs().max())
        self.assertLess(error, 1e-4)
        self.assertEqual(runner.generate_greedy(self.prompt, 4), self.tokens)
        print("three-stage logits max_abs:", error, "placements:", runner.placements())

    def test_three_transformer_stages_match_single_device(self):
        runner = PipelineRunner(self.model, ["cuda:0", "cuda:1", "cpu"])
        self._check(runner)
        self.assertEqual(runner.placements()["layer0"], "cuda:0")
        self.assertEqual(runner.placements()["layer1"], "cuda:1")
        self.assertEqual(runner.placements()["layer2"], "cpu")
        self.assertEqual(runner.placements()["lm_head"], "cpu")

    def test_real_hybrid_planner_contract_executes(self):
        embed, layers, head = layer_byte_sizes(self.model)
        plan = plan_hybrid_offload(
            [LayerCost(i, size) for i, size in enumerate(layers)],
            gpus=[GpuBudget("cuda:0", embed + layers[0]), GpuBudget("cuda:1", layers[1])],
            cpu_ram_bytes=layers[2] + head, scratch_reserve_bytes=0,
            embed_bytes=embed, head_bytes=head,
        )
        self.assertEqual(plan.layers_on("cpu"), [2])
        runner = PipelineRunner(self.model, plan)
        self._check(runner)

    def test_invalid_plan_does_not_move_any_weights(self):
        before = [str(next(layer.parameters()).device) for layer in self.model.module.layers]
        for plan in (["cuda:0", "cuda:999", "cpu"], ["cuda:0"], ["cpu", "cuda", "cpu"]):
            with self.assertRaises(ValueError):
                PipelineRunner(self.model, plan)
            self.assertEqual(before, [str(next(layer.parameters()).device) for layer in self.model.module.layers])
        runner = PipelineRunner(self.model, OffloadPlan(["cuda:0", "cuda:1", "cpu"]))
        for ids in ([], [-1], [True], [self.model.config["vocab_size"]]):
            with self.assertRaises(ValueError):
                runner.forward(ids)
            with self.assertRaises(ValueError):
                runner.generate_greedy(ids, 0)
        self.assertEqual(runner.generate_greedy(self.prompt, 0), [])
        with self.assertRaises(ValueError):
            runner.generate_greedy(self.prompt, -1)


if __name__ == "__main__":
    unittest.main()
