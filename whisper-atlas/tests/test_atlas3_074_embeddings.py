"""Tests for ATLAS3-074-R2: native hidden-state and embedding extractor."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.native.runtime.native_embeddings import (  # noqa: E402
    ERR_BAD_HIDDEN,
    ERR_BAD_POOL,
    ERR_EMPTY_INPUT,
    ERR_TOO_MANY,
    MAX_INPUTS,
    POOL_CLS,
    POOL_LAST,
    POOL_MEAN,
    EmbeddingError,
    EmbeddingExtractor,
    l2_normalise,
    pool,
)


def fake_hidden(token_ids):
    """Deterministic per-token hidden states: row t = [id, id*2, 1]."""
    return [[float(t), float(t) * 2.0, 1.0] for t in token_ids]


def ext(fn=fake_hidden, dim=3):
    return EmbeddingExtractor(fn, model_name="atlas-test", dim=dim)


def test_mean_pool_averages_each_dimension():
    assert pool([[1.0, 2.0], [3.0, 6.0]], POOL_MEAN) == [2.0, 4.0]


def test_last_pool_returns_final_token():
    assert pool([[1.0, 2.0], [3.0, 6.0]], POOL_LAST) == [3.0, 6.0]


def test_cls_pool_returns_first_token():
    assert pool([[1.0, 2.0], [3.0, 6.0]], POOL_CLS) == [1.0, 2.0]


def test_single_token_all_pools_agree():
    h = [[0.5, -0.5]]
    assert pool(h, POOL_MEAN) == pool(h, POOL_LAST) == pool(h, POOL_CLS) == [0.5, -0.5]


def test_l2_normalise_gives_unit_length():
    v = l2_normalise([3.0, 4.0])
    assert v == pytest.approx([0.6, 0.8])
    assert math.sqrt(sum(x * x for x in v)) == pytest.approx(1.0)


def test_l2_normalise_refuses_zero_vector():
    with pytest.raises(EmbeddingError) as e:
        l2_normalise([0.0, 0.0])
    assert e.value.code == ERR_BAD_HIDDEN


def test_unknown_pooling_is_refused():
    with pytest.raises(EmbeddingError) as e:
        pool([[1.0]], "max")
    assert e.value.code == ERR_BAD_POOL


def test_ragged_hidden_matrix_is_refused():
    with pytest.raises(EmbeddingError) as e:
        pool([[1.0, 2.0], [3.0]], POOL_MEAN)
    assert e.value.code == ERR_BAD_HIDDEN


def test_empty_hidden_matrix_is_refused():
    with pytest.raises(EmbeddingError) as e:
        pool([], POOL_MEAN)
    assert e.value.code == ERR_BAD_HIDDEN


def test_response_matches_openai_shape():
    out = ext().embed([[1, 2, 3]], pooling=POOL_MEAN, normalise=False)
    assert out["object"] == "list"
    assert out["model"] == "atlas-test"
    assert out["data"][0]["object"] == "embedding"
    assert out["data"][0]["index"] == 0
    assert set(out["usage"]) == {"prompt_tokens", "total_tokens"}


def test_mean_embedding_values_for_known_input_without_normalising():
    out = ext().embed([[1, 2, 3]], pooling=POOL_MEAN, normalise=False)
    # tokens 1,2,3 -> rows [1,2,1],[2,4,1],[3,6,1]; mean = [2,4,1]
    assert out["data"][0]["embedding"] == pytest.approx([2.0, 4.0, 1.0])


def test_normalised_embedding_is_unit_length_by_default():
    out = ext().embed([[1, 2, 3]])
    vec = out["data"][0]["embedding"]
    assert math.sqrt(sum(x * x for x in vec)) == pytest.approx(1.0)


def test_batch_keeps_input_order_and_indices():
    out = ext().embed([[5], [7], [9]], pooling=POOL_LAST, normalise=False)
    assert [d["index"] for d in out["data"]] == [0, 1, 2]
    assert [d["embedding"][0] for d in out["data"]] == [5.0, 7.0, 9.0]


def test_usage_counts_all_tokens_in_the_batch():
    out = ext().embed([[1, 2], [3, 4, 5]])
    assert out["usage"]["prompt_tokens"] == 5
    assert out["usage"]["total_tokens"] == 5


def test_extractor_asks_for_hidden_states_once_per_input():
    calls = []

    def spy(tokens):
        calls.append(list(tokens))
        return fake_hidden(tokens)

    ext(spy).embed([[1, 2], [3]])
    assert calls == [[1, 2], [3]]


def test_hidden_row_count_mismatch_is_refused():
    def short(tokens):
        return fake_hidden(tokens)[:-1]

    with pytest.raises(EmbeddingError) as e:
        ext(short).embed([[1, 2, 3]])
    assert e.value.code == ERR_BAD_HIDDEN


def test_wrong_dimension_is_refused():
    with pytest.raises(EmbeddingError) as e:
        ext(dim=4).embed([[1, 2]])
    assert e.value.code == ERR_BAD_HIDDEN


def test_empty_batch_is_refused():
    with pytest.raises(EmbeddingError) as e:
        ext().embed([])
    assert e.value.code == ERR_EMPTY_INPUT


def test_input_with_no_tokens_is_refused():
    with pytest.raises(EmbeddingError) as e:
        ext().embed([[1], []])
    assert e.value.code == ERR_EMPTY_INPUT


def test_too_many_inputs_is_refused():
    with pytest.raises(EmbeddingError) as e:
        ext().embed([[1]] * (MAX_INPUTS + 1))
    assert e.value.code == ERR_TOO_MANY


def test_unknown_pooling_at_extractor_level_is_refused():
    with pytest.raises(EmbeddingError) as e:
        ext().embed([[1]], pooling="sum")
    assert e.value.code == ERR_BAD_POOL
