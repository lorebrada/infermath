import pytest

from infermath.models import LLAMA_2_7B, LLAMA_31_8B, LLAMA_31_70B, MODELS, get_model


@pytest.mark.parametrize("model", list(MODELS.values()), ids=list(MODELS))
def test_parameter_count_from_shape_matches_the_checkpoint(model):
    assert model.params == model.published_params


def test_known_parameter_counts():
    # The totals the model pages report, as rounded there.
    assert round(LLAMA_31_8B.params / 1e9, 2) == 8.03
    assert round(LLAMA_31_70B.params / 1e9, 1) == 70.6
    assert round(LLAMA_2_7B.params / 1e9, 2) == 6.74


def test_kv_bytes_per_token():
    # 2 (K and V) x layers x kv heads x head dim x 2 bytes
    assert LLAMA_31_8B.kv_bytes_per_token("bf16") == 2 * 32 * 8 * 128 * 2 == 131_072
    assert LLAMA_31_70B.kv_bytes_per_token("bf16") == 327_680
    assert LLAMA_31_70B.kv_bytes_per_token("fp8") == 163_840


def test_grouped_query_attention_shrinks_the_cache():
    # Llama 2 7B has one KV head per query head; Llama 3.1 8B shares each KV
    # head between four query heads, so its cache is 4x smaller per token.
    assert LLAMA_2_7B.kv_bytes_per_token() == 4 * LLAMA_31_8B.kv_bytes_per_token()


def test_matmul_params_exclude_embedding_and_norms():
    m = LLAMA_31_8B
    norms = (2 * m.n_layers + 1) * m.d_model
    assert m.matmul_params == m.params - m.vocab_size * m.d_model - norms


def test_attention_flops_grow_linearly_with_context():
    m = LLAMA_31_70B
    assert m.attention_flops_per_token(0) == 0
    assert m.attention_flops_per_token(2000) == 2 * m.attention_flops_per_token(1000)


def test_unknown_model():
    with pytest.raises(KeyError, match="known"):
        get_model("gpt-5")
