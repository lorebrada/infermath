import pytest

from infermath.models import (
    DEEPSEEK_V3,
    LLAMA_2_7B,
    LLAMA_31_8B,
    LLAMA_31_70B,
    MIXTRAL_8X7B,
    MODELS,
    QWEN3_30B_A3B,
    get_model,
)

EXACT = [m for m in MODELS.values() if m.published_params is not None]
ROUNDED = [m for m in MODELS.values() if m.reported_billions is not None]


@pytest.mark.parametrize("model", EXACT, ids=[m.key for m in EXACT])
def test_parameter_count_from_shape_matches_the_checkpoint(model):
    assert model.params == model.published_params


@pytest.mark.parametrize("model", ROUNDED, ids=[m.key for m in ROUNDED])
def test_total_and_active_parameters_match_the_model_page(model):
    # Within one unit of the last digit the page gives: 46.7 and 12.9 for
    # Mixtral, 30.5 and 3.3 for Qwen3 (which truncates 3.35), 671 and 37 for
    # DeepSeek-V3.
    total, active = model.reported_billions
    unit = 0.1 if total != int(total) else 1.0
    assert abs(model.params / 1e9 - total) < unit
    assert abs(model.active_params / 1e9 - active) < unit
    skipped = model.moe_layers * (model.moe.n_experts - model.moe.top_k) * model.expert_params
    assert model.params == model.active_params + skipped


def test_deepseek_v3_count_is_the_main_model():
    # 671,026,419,200: the 671B of the main model, without the 14B of the
    # multi-token prediction module that brings the checkpoint to 685B.
    assert DEEPSEEK_V3.params == 671_026_419_200


def test_multi_head_latent_attention_caches_a_small_vector():
    # One latent of 512 and one rotary key of 64 per layer, instead of keys and
    # values for 128 heads: 70,272 bytes per token in BF16 for a 671B model,
    # under a quarter of Llama 3.1 70B's cache.
    assert DEEPSEEK_V3.kv_bytes_per_token("bf16") == 61 * (512 + 64) * 2 == 70_272
    assert DEEPSEEK_V3.kv_bytes_per_token() < LLAMA_31_70B.kv_bytes_per_token() / 4


def test_expected_experts():
    moe = DEEPSEEK_V3.moe
    assert moe.expected_experts(0) == 0
    assert moe.expected_experts(1) == pytest.approx(8)
    # Two tokens overlap a little: 256 * (1 - (248/256)^2).
    assert moe.expected_experts(2) == pytest.approx(256 * (1 - (248 / 256) ** 2))
    assert moe.expected_experts(10_000) == pytest.approx(256)


def test_a_mixture_of_experts_reads_more_weights_as_the_batch_grows():
    m = MIXTRAL_8X7B
    one = m.weight_bytes_read(1)
    assert one == pytest.approx(m.active_matmul_params * 2)
    assert m.weight_bytes_read(4) > one
    assert m.weight_bytes_read(1000) == pytest.approx(m.matmul_params * 2, rel=1e-6)
    # A dense model reads the same whatever the batch.
    assert LLAMA_31_8B.weight_bytes_read(1) == LLAMA_31_8B.weight_bytes_read(1000)


def test_qk_norm_and_router_are_counted():
    q = QWEN3_30B_A3B
    per_layer_attention = 2048 * 32 * 128 + 2 * 2048 * 4 * 128 + 32 * 128 * 2048 + 2 * 128
    assert q.attention_params_per_layer == per_layer_attention
    assert q.moe_params_per_layer == 128 * 3 * 2048 * 768 + 2048 * 128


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
