"""ATLAS-415 acceptance: speculative output 100% identical to target-only greedy.

pytest tests/test_speculative_decode.py — exact lossless verification loop:
synthetic table models pin the accept/correct/bonus logic precisely; real
TorchCudaModels (llama target = golden, draft = qwen2-tiny weights loaded
through the same adapter) prove losslessness end-to-end with target-call
counting (one parallel verify per round).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.decode.speculative import SpeculativeDecoder, TorchModelAdapter  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402

VOCAB = 16


def _one_hot(tok, n=VOCAB):
    row = [0.0] * n
    row[tok] = 10.0
    return row


class TableTarget:
    """Target whose greedy next token follows a fixed table by last token."""

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def logits(self, ids):
        self.calls += 1
        return [_one_hot(self.table[prev]) for prev in ids]


class TableDraft:
    """Draft proposing from its own (possibly wrong) table by last token."""

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def next_logits(self, ids):
        self.calls += 1
        return _one_hot(self.table[ids[-1]])


def _target_only(table, prompt, n):
    ids = list(prompt)
    for _ in range(n):
        ids.append(table[ids[-1]])
    return ids[len(prompt):]


def test_perfect_draft_all_accepted_plus_bonus():
    table = [(i + 1) % VOCAB for i in range(VOCAB)]
    target = TableTarget(table)
    dec = SpeculativeDecoder(TableDraft(table), target, gamma=4)
    out, stats = dec.decode([3], 9)
    assert out == _target_only(table, [3], 9)
    assert stats.accepted == 8  # 4 + 4 accepted, bonuses not counted as accepted
    assert stats.target_calls == 2 and target.calls == 2  # one verify per round
    assert stats.rounds == 2


def test_wrong_draft_corrected_losslessly():
    table = [(i + 1) % VOCAB for i in range(VOCAB)]
    wrong = [(i + 5) % VOCAB for i in range(VOCAB)]  # never matches successor
    dec = SpeculativeDecoder(TableDraft(wrong), TableTarget(table), gamma=4)
    out, stats = dec.decode([3], 10)
    assert out == _target_only(table, [3], 10)
    assert stats.accepted == 0
    assert stats.target_calls == 10  # correction-only rounds still progress 1/round


def test_partial_acceptance_then_correction():
    table = [(i + 1) % VOCAB for i in range(VOCAB)]

    class FlakyDraft:
        def __init__(self):
            self.calls = 0

        def next_logits(self, ids):
            self.calls += 1
            # Right on the first proposal of each round, wrong afterwards:
            # per-round this accepts exactly 1 draft token then corrects.
            if len(ids) % 2 == 1:
                return _one_hot(table[ids[-1]])
            return _one_hot((table[ids[-1]] + 3) % VOCAB)

    dec = SpeculativeDecoder(FlakyDraft(), TableTarget(table), gamma=4)
    out, stats = dec.decode([3], 12)
    assert out == _target_only(table, [3], 12)
    assert stats.accepted == stats.rounds  # exactly one accepted per round


def test_max_new_not_multiple_of_gamma_and_validation():
    table = [(i + 1) % VOCAB for i in range(VOCAB)]
    dec = SpeculativeDecoder(TableDraft(table), TableTarget(table), gamma=4)
    out, _ = dec.decode([3], 7)
    assert out == _target_only(table, [3], 7) and len(out) == 7
    with pytest.raises(ValueError):
        dec.decode([], 4)
    with pytest.raises(ValueError):
        dec.decode([1], -1)
    with pytest.raises(ValueError):
        SpeculativeDecoder(TableDraft(table), TableTarget(table), gamma=0)


def test_real_models_lossless_vs_target_only():
    ref = load_reference()
    target_model = TorchCudaModel.from_source(
        SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0])), device="cpu")
    qwen = Path(golden_path("../golden_qwen2_tiny/model_f32.gguf")).resolve()
    draft_model = TorchCudaModel.from_source(GGUFSource(qwen), device="cpu")
    dec = SpeculativeDecoder(TorchModelAdapter(draft_model),
                             TorchModelAdapter(target_model), gamma=4)
    out, stats = dec.decode(ref["prompt_ids"], 8)
    target_only = target_model.generate_greedy(ref["prompt_ids"], 8)
    assert out == target_only == ref["expected_greedy_next_8"]  # 100% identical (acceptance)
    assert stats.target_calls == stats.rounds
    # Same-weights draft: every proposal accepted, verification batches rounds.
    dec2 = SpeculativeDecoder(TorchModelAdapter(target_model),
                              TorchModelAdapter(target_model), gamma=4)
    out2, stats2 = dec2.decode(ref["prompt_ids"], 8)
    assert out2 == target_only
    assert stats2.target_calls == 2 and stats2.accepted == 7


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: speculative greedy output 100% identical to target-only decode (synthetic + real models)")
        print("ATLAS-415 PASS: exact lossless speculative verification loop")
    raise SystemExit(rc)
