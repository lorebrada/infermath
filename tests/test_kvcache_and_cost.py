import math

import pytest

from infermath.cost import cost_per_million_tokens
from infermath.hardware import H100_SXM, MI300X
from infermath.kvcache import kv_cache_bytes, max_batch, max_cached_tokens
from infermath.models import LLAMA_31_8B, LLAMA_31_70B


def test_a_32k_context_of_llama_70b_is_10_gib():
    assert kv_cache_bytes(LLAMA_31_70B, 32_768) == 10 * 2**30


def test_llama_70b_in_bf16_does_not_fit_on_one_h100():
    assert max_cached_tokens(H100_SXM, LLAMA_31_70B) == 0


def test_tokens_that_fit_next_to_the_weights():
    budget = 4 * 80e9 * 0.9 - LLAMA_31_70B.params * 2
    expected = math.floor(budget / 327_680)
    assert max_cached_tokens(H100_SXM, LLAMA_31_70B, tp=4) == expected
    assert max_batch(H100_SXM, LLAMA_31_70B, 8192, tp=4) == expected // 8192


def test_more_memory_fits_more_tokens():
    assert max_cached_tokens(MI300X, LLAMA_31_8B) > max_cached_tokens(H100_SXM, LLAMA_31_8B)


def test_fp8_cache_doubles_capacity_for_the_same_budget():
    bf16 = max_cached_tokens(H100_SXM, LLAMA_31_8B, kv_dtype="bf16")
    fp8 = max_cached_tokens(H100_SXM, LLAMA_31_8B, kv_dtype="fp8")
    assert fp8 in (2 * bf16, 2 * bf16 + 1)


def test_cost_per_million_tokens():
    # $2 per hour at 1,000 tokens/s: 3.6M tokens per hour.
    assert cost_per_million_tokens(2.0, 1000) == pytest.approx(2.0 / 3.6)
    assert cost_per_million_tokens(2.0, 1000, devices=4) == pytest.approx(8.0 / 3.6)
    with pytest.raises(ValueError):
        cost_per_million_tokens(2.0, 0)


def test_bad_memory_fraction():
    with pytest.raises(ValueError):
        max_cached_tokens(H100_SXM, LLAMA_31_8B, memory_fraction=1.5)
