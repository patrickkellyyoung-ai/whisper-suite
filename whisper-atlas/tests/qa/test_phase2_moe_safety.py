"""Adversarial MoE routing, real mmap slice bounds and missing-shard checks."""
from __future__ import annotations

import hashlib
import json
import mmap
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.config import MoEConfig
from atlas.moe.dispatch import dispatch_tokens
from atlas.moe.expert_slice import ExpertSliceError, ExpertSlicer
from atlas.moe.router import route_experts
from atlas.sources.sharded_safetensors import MissingShardError, ShardedSafetensorsSource


class Phase2MoESafetyTests(unittest.TestCase):
    def test_nan_and_infinite_router_logits_rejected_before_execution(self):
        config = MoEConfig(4, 2, routing_func="sigmoid")
        for mode in ("softmax", "sigmoid"):
            config = MoEConfig(4, 2, routing_func=mode)
            for bad in (float("nan"), float("inf"), -float("inf")):
                logits = torch.tensor([[1.0, bad, -1.0, 0.0]])
                before = logits.clone()
                with self.subTest(mode=mode, bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                    route_experts(logits, config)
                torch.testing.assert_close(logits, before, equal_nan=True)
        ids, weights = route_experts(torch.tensor([[1.0, 0.0, -1.0, 0.5]]), config)
        self.assertEqual(ids.shape, (1, 2))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertAlmostEqual(weights.sum().item(), 1.0, places=6)

    def test_dispatch_bounds_fail_before_experts_and_recovery_succeeds(self):
        hidden = torch.ones(3, 4)
        executed = []
        def expert(x):
            executed.append(x.shape)
            return 2 * x
        for bad in (-1, 2, 2 ** 62):
            ids = torch.tensor([[0, 1], [0, bad], [1, 0]], dtype=torch.long)
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "bounds"):
                dispatch_tokens(hidden, ids, torch.full((3, 2), 0.5), [expert, expert])
            self.assertEqual(executed, [])
        valid_ids = torch.tensor([[0, 1], [0, 1], [1, 0]])
        output = dispatch_tokens(hidden, valid_ids, torch.full((3, 2), 0.5), [expert, expert])
        torch.testing.assert_close(output, 2 * hidden)
        self.assertEqual(len(executed), 2)

    def test_real_mmap_expert_bounds_and_file_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experts.bin"
            original = struct.pack("<36f", *(float(i) for i in range(36)))
            path.write_bytes(original)
            before = hashlib.sha256(original).hexdigest()
            with path.open("rb") as stream:
                mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
                slicer = ExpertSlicer(mapping, n_experts=3, out_features=3,
                                      in_features=4, ggml_type="F32", base_offset=128)
                try:
                    for bad in (-1, 3, 2 ** 62):
                        with self.subTest(bad=bad), self.assertRaises(IndexError):
                            slicer.view(bad)
                    for bad in (True, 1.0, "1"):
                        with self.subTest(bad=bad), self.assertRaises(TypeError):
                            slicer.view(bad)
                    for bad_row in (-1, 3, True):
                        with self.subTest(row=bad_row), self.assertRaises(IndexError):
                            slicer.row(0, bad_row)
                    last = slicer[2]
                    try:
                        self.assertEqual(last.end, len(original))
                        self.assertEqual(last.file_offset, 128 + 96)
                        self.assertEqual(struct.unpack("<12f", last.view), tuple(float(i) for i in range(24, 36)))
                        self.assertTrue(last.view.readonly)
                    finally:
                        last.view.release()
                finally:
                    slicer.release()
                    mapping.close()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_truncated_and_wrong_block_geometry_fail(self):
        cases = [
            (bytearray(143), dict(n_experts=3, out_features=3, in_features=4, ggml_type="F32")),
            (bytearray(145), dict(n_experts=3, out_features=3, in_features=4, ggml_type="F32")),
            (bytearray(144), dict(n_experts=3, out_features=3, in_features=31, ggml_type="Q8_0")),
            (bytearray(144), dict(n_experts=0, out_features=3, in_features=4, ggml_type="F32")),
        ]
        for data, geometry in cases:
            with self.subTest(geometry=geometry), self.assertRaises(ExpertSliceError):
                ExpertSlicer(data, **geometry)

    def test_missing_real_shard_has_structured_error_and_no_phantom_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor = "model.layers.0.mlp.experts.1.gate_proj.weight"
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"metadata": {}, "weight_map": {tensor: "missing.safetensors"}}))
            before = index.read_bytes()
            source = ShardedSafetensorsSource(root)
            try:
                with self.assertRaises(MissingShardError) as error:
                    source.get_tensor(tensor)
                diagnostic = error.exception.to_dict()
                self.assertEqual(diagnostic["code"], "MISSING_SHARD")
                self.assertEqual(diagnostic["affected_tensors"], [tensor])
                self.assertEqual(diagnostic["shard"], "missing.safetensors")
                self.assertEqual(source.opened_shards, [])
            finally:
                source.close()
            self.assertEqual(index.read_bytes(), before)
            self.assertEqual(list(root.iterdir()), [index])

    def test_expert_shard_removed_after_index_open_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor = "model.layers.0.mlp.experts.0.up_proj.weight"
            shard = root / "expert.safetensors"
            header = json.dumps({tensor: {"dtype": "F32", "shape": [3, 4],
                                         "data_offsets": [0, 48]}}).encode()
            shard.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<12f", *range(12)))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": {tensor: shard.name}}))
            source = ShardedSafetensorsSource(root)
            shard.unlink()
            try:
                with self.assertRaises(MissingShardError):
                    source.get_tensor(tensor)
                self.assertEqual(source.opened_shards, [])
            finally:
                source.close()

    def test_cuda_invalid_routes_do_not_poison_later_operations(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        hidden = torch.ones(2, 4, device="cuda")
        weights = torch.ones(2, 1, device="cuda")
        with self.assertRaisesRegex(ValueError, "bounds"):
            dispatch_tokens(hidden, torch.tensor([[0], [-1]], device="cuda"), weights, [lambda x: x])
        with self.assertRaisesRegex(ValueError, "finite"):
            route_experts(torch.tensor([[float("nan"), 0.0]], device="cuda"), MoEConfig(2, 1))
        torch.cuda.synchronize()
        output = dispatch_tokens(hidden, torch.zeros(2, 1, dtype=torch.long, device="cuda"),
                                 weights, [lambda x: x * 3])
        torch.testing.assert_close(output, 3 * hidden)


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Phase2MoESafetyTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS433_MOE_SAFETY_OK")


if __name__ == "__main__":
    main()
