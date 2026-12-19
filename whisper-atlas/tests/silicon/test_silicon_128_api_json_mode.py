import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.sampling.grammar import JsonGrammarError
from atlas.silicon.api_json_mode import generate_json, response_constraint
from atlas.silicon.nvrtc_driver import get_driver

FORMAT = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": {
    "type": "object", "properties": {"x": {"type": "integer", "enum": [1, 2]}},
    "required": ["x"], "additionalProperties": False}}}
VOCAB = ["", "{", "}", '"x"', ":", ",", "1", "2", "true", '"y"', "[]", ""]
LOGITS_CU = r'''
extern "C" __global__ void scores(float* output, int count, float phase) {
    int i = threadIdx.x;
    if (i < count) output[i] = sinf((float)i * 0.3f + phase);
}
'''


@pytest.mark.parametrize("device", [0, 1])
def test_actual_native_logits_and_grammar_generate_schema_valid_json(device):
    assert torch.cuda.device_count() >= 2, "requires both live CUDA devices"
    bridge = get_driver()
    function = bridge.get_function(LOGITS_CU, "scores", device_idx=device)
    phases = []

    def model(context):
        phase = len(context) * 0.2
        phases.append(phase)
        with torch.cuda.device(device):
            output = torch.empty(len(VOCAB), dtype=torch.float32, device=f"cuda:{device}")
            bridge.launch(function, (1, 1, 1), (32, 1, 1), [output, len(VOCAB), phase],
                          stream_ptr=torch.cuda.current_stream(device).cuda_stream)
            expected = torch.tensor([math.sin(i * 0.3 + phase) for i in range(len(VOCAB))])
            torch.testing.assert_close(output.cpu(), expected, rtol=2e-5, atol=2e-5)
            return output

    result = generate_json(model, (), VOCAB, FORMAT, device=f"cuda:{device}", eos_token_id=0, max_tokens=16)
    assert json.loads(result["content"]) == result["parsed"]
    assert set(result["parsed"]) == {"x"} and type(result["parsed"]["x"]) is int
    assert result["parsed"]["x"] in {1, 2}
    assert result["finish_reason"] == "stop" and result["token_ids"][-1] == 0
    assert len(phases) == len(result["token_ids"])
    print(f"SILICON-128 cuda:{device}: {result}")


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "cuda:1"])
def test_multichar_tokens_exact_mask_and_eos(device):
    tokens = ["", '{"x":1}', '{"x":"bad"}', '{"y":2}', '[]', '{"x":2}', ""]
    policy = response_constraint(FORMAT, tokens, device=device, eos_token_id=0)
    raw = torch.tensor([99., 2., 100., 90., 88., 3., 120.], device=device)
    masked = policy.mask_logits(raw)
    expected = torch.tensor([-math.inf, 2., -math.inf, -math.inf, -math.inf, 3., -math.inf])
    torch.testing.assert_close(masked.cpu(), expected)
    with pytest.raises(JsonGrammarError, match="EOS"):
        policy.accept(0)
    policy.accept(5)
    assert policy.finish() == {"x": 2}
    masked = policy.mask_logits(raw)
    assert torch.isfinite(masked).nonzero().flatten().tolist() == [0]
    policy.accept(0)
    with pytest.raises(JsonGrammarError, match="stopped"):
        policy.mask_logits(raw)


def test_formats_unsupported_constraints_dead_ends_and_request_isolation():
    assert response_constraint(None, VOCAB, device="cpu") is None
    assert response_constraint({"type": "text"}, VOCAB, device="cpu") is None
    object_mode = response_constraint({"type": "json_object"}, ['{"free":true}'], device="cpu")
    object_mode.accept(0)
    assert object_mode.finish() == {"free": True}
    for keyword in ("pattern", "$ref", "oneOf"):
        invalid = copy.deepcopy(FORMAT)
        invalid["json_schema"]["schema"]["properties"]["x"][keyword] = "unsupported"
        with pytest.raises(ValueError, match="unsupported"):
            response_constraint(invalid, VOCAB, device="cpu")
    supplied = copy.deepcopy(FORMAT)
    policy = response_constraint(supplied, ['{"x":1}', '{"x":9}'], device="cpu")
    supplied["json_schema"]["schema"]["properties"]["x"]["enum"] = [9]
    assert policy.allowed_ids() == [0]
    with pytest.raises(JsonGrammarError, match="finite"):
        policy.mask_logits(torch.full((2,), -math.inf))
    with pytest.raises(ValueError, match="NaN"):
        policy.mask_logits(torch.tensor([math.nan, 1.]))
    with pytest.raises(JsonGrammarError, match="incomplete"):
        generate_json(lambda context: torch.ones(len(VOCAB)), (), VOCAB, FORMAT,
                      device="cpu", eos_token_id=0, max_tokens=1)


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-128 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
