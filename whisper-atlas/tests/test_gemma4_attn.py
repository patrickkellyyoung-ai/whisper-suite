"""Independent scalar attention reference for ATLAS-390."""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.gemma4_attn import GemmaAttention, softcap_logits


def reference(q, k, v, window, cap, scalar, query_weight, key_weight):
    output = torch.zeros_like(q)
    ratio = q.shape[1] // k.shape[1]
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            kv_head = head // ratio
            for position in range(q.shape[2]):
                q_vector = q[batch, head, position]
                q_vector = q_vector / torch.sqrt(q_vector.square().mean() + 1e-6)
                q_vector = q_vector * (1 + query_weight)
                indices = range(max(0, position - window + 1) if window else 0, position + 1)
                scores, values = [], []
                for index in indices:
                    k_vector = k[batch, kv_head, index]
                    k_vector = k_vector / torch.sqrt(k_vector.square().mean() + 1e-6)
                    k_vector = k_vector * (1 + key_weight)
                    score = torch.dot(q_vector, k_vector) / math.sqrt(scalar)
                    scores.append(cap * torch.tanh(score / cap) if cap else score)
                    values.append(v[batch, kv_head, index])
                probabilities = torch.softmax(torch.stack(scores), 0)
                output[batch, head, position] = (
                    torch.stack(values) * probabilities[:, None]
                ).sum(0)
    return output


@pytest.mark.parametrize("layer,window", [(0, 3), (1, None)])
@pytest.mark.parametrize("cap", [None, 0.7, 50.0])
def test_matches_independent_gemma_reference_within_one_e_minus_four(layer, window, cap):
    generator = torch.Generator().manual_seed(390)
    q = torch.randn(2, 4, 6, 8, generator=generator)
    k = torch.randn(2, 2, 6, 8, generator=generator)
    v = torch.randn(2, 2, 6, 8, generator=generator)
    qw = torch.linspace(-0.2, 0.3, 8)
    kw = torch.linspace(0.1, -0.1, 8)
    attention = GemmaAttention(3, attention_softcap=cap, query_pre_attn_scalar=12)
    actual = attention(q, k, v, layer_index=layer, query_norm_weight=qw, key_norm_weight=kw)
    expected = reference(q, k, v, window, cap, 12, qw, kw)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    decoded = attention(q[:, :, -1:], k, v, layer_index=layer,
                        query_norm_weight=qw, key_norm_weight=kw)
    torch.testing.assert_close(decoded, expected[:, :, -1:], atol=1e-4, rtol=1e-4)


def test_explicit_positions_preserve_local_window_after_cache_eviction():
    generator = torch.Generator().manual_seed(391)
    q = torch.randn(1, 2, 1, 8, generator=generator)
    k = torch.randn(1, 1, 4, 8, generator=generator)
    v = torch.randn_like(k)
    attention = GemmaAttention(3, attention_softcap=2)
    expected = attention(q, k, v, layer_index=0)
    actual = attention(q, k, v, layer_index=0,
                       query_positions=torch.tensor([103]),
                       key_positions=torch.arange(100, 104))
    torch.testing.assert_close(actual, expected)


def test_final_softcap_and_padding_are_finite_and_bounded():
    attention = GemmaAttention(3, final_softcap=30)
    logits = torch.tensor([-1e5, -10, 0, 10, 1e5])
    expected = 30 * torch.tanh(logits / 30)
    torch.testing.assert_close(attention.cap_output_logits(logits), expected)
    q = torch.ones(1, 1, 2, 4)
    output = attention(q, q, q, layer_index=0, attention_mask=torch.zeros(2, 2, dtype=torch.bool))
    assert torch.equal(output, torch.zeros_like(output))
    assert softcap_logits(logits, None) is logits


def test_explicit_model_schedule_and_invalid_geometry():
    attention = GemmaAttention(4, layer_types=["global", "sliding", "sliding"])
    assert attention.layer_type(0) == "global"
    with pytest.raises(ValueError, match="schedule"):
        attention.layer_type(3)
    q = torch.ones(1, 3, 2, 4)
    k = torch.ones(1, 2, 2, 4)
    with pytest.raises(ValueError, match="GQA"):
        attention(q, k, k, layer_index=0)
    with pytest.raises(ValueError, match="both"):
        attention(k, k, k, layer_index=0, key_positions=torch.arange(2))
    with pytest.raises(ValueError, match="increasing"):
        attention(k, k, k, layer_index=0, key_positions=torch.tensor([1, 0]),
                  query_positions=torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="weight"):
        attention(k, k, k, layer_index=0, key_norm_weight=torch.ones(5))
    with pytest.raises(ValueError, match="bool"):
        attention(k, k, k, layer_index=0, attention_mask=torch.zeros(2, 2))


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_390_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
