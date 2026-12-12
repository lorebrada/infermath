import math

import pytest

from infermath.hardware import A100_SXM_80GB, ACCELERATORS, B200, H100_SXM, H200_SXM, MI300X, MI355X
from infermath.models import DEEPSEEK_V3, LLAMA_31_8B, LLAMA_31_70B, MIXTRAL_8X7B
from infermath.roofline import (
    critical_batch,
    decode_step,
    model_critical_batch,
    prefill_flops,
    prefill_time,
)


def test_critical_batch_values():
    assert critical_batch(H100_SXM, "bf16") == pytest.approx(989.5 / 3.35)  # 295.4
    assert critical_batch(H200_SXM, "bf16") == pytest.approx(989.5 / 4.8)  # 206.1
    assert critical_batch(A100_SXM_80GB, "bf16") == pytest.approx(312 / 2.039)  # 153.0
    assert critical_batch(MI300X, "bf16") == pytest.approx(1307.4 / 5.3)  # 246.7
    assert critical_batch(B200, "bf16") == pytest.approx(2250 / 7.7)  # 292.2
    assert critical_batch(MI355X, "bf16") == pytest.approx(2516.6 / 8)  # 314.6


@pytest.mark.parametrize("acc", list(ACCELERATORS.values()), ids=list(ACCELERATORS))
def test_critical_batch_does_not_depend_on_precision(acc):
    # Twice the FLOP rate at half the bytes per weight cancels out.
    values = [critical_batch(acc, dtype) for dtype in acc.dense_flops]
    assert max(values) == pytest.approx(min(values), rel=1e-4)


def test_more_bandwidth_lowers_the_critical_batch():
    # H200 has the same compute as H100 and 43% more bandwidth.
    assert H200_SXM.peak_flops("bf16") == H100_SXM.peak_flops("bf16")
    assert critical_batch(H200_SXM) < critical_batch(H100_SXM)


def test_decode_crosses_from_memory_to_compute_bound_at_the_critical_batch():
    b_star = critical_batch(H100_SXM)
    below = decode_step(H100_SXM, LLAMA_31_8B, math.floor(b_star), context=0)
    above = decode_step(H100_SXM, LLAMA_31_8B, math.ceil(b_star), context=0)
    assert below.bound == "memory"
    assert above.bound == "compute"


def test_batch_one_decode_is_weight_bandwidth():
    step = decode_step(H100_SXM, LLAMA_31_8B, batch=1, context=0)
    expected = LLAMA_31_8B.matmul_params * 2 / 3.35e12
    assert step.memory_time == pytest.approx(expected)  # about 4.48 ms
    assert step.tokens_per_second == pytest.approx(1 / expected)


def test_long_contexts_keep_large_batches_memory_bound():
    # Above the critical batch, but each sequence reads 10 GiB of KV cache.
    step = decode_step(H100_SXM, LLAMA_31_70B, batch=400, context=32_768, tp=8)
    assert step.bound == "memory"
    assert step.kv_bytes > 10 * step.weight_bytes


def test_tensor_parallelism_divides_time():
    one = decode_step(H100_SXM, LLAMA_31_70B, batch=16, context=1024, tp=1)
    four = decode_step(H100_SXM, LLAMA_31_70B, batch=16, context=1024, tp=4)
    assert four.time == pytest.approx(one.time / 4)


def test_fp8_weights_halve_weight_traffic():
    bf16 = decode_step(H100_SXM, LLAMA_31_8B, batch=1, context=0, dtype="bf16")
    fp8 = decode_step(H100_SXM, LLAMA_31_8B, batch=1, context=0, dtype="fp8")
    assert fp8.weight_bytes == pytest.approx(bf16.weight_bytes / 2)


def test_prefill():
    m = LLAMA_31_8B
    assert prefill_flops(m, 1) == pytest.approx(
        m.linear_flops_per_token() + m.attention_flops_per_token(1)
    )
    # The attention term is quadratic in the prompt length.
    att = prefill_flops(m, 2000) - 2000 * m.linear_flops_per_token()
    att_half = prefill_flops(m, 1000) - 1000 * m.linear_flops_per_token()
    assert att / att_half == pytest.approx(4, rel=1e-3)
    assert prefill_time(H100_SXM, m, 1000) == pytest.approx(prefill_flops(m, 1000) / 989.5e12)


def test_rejects_nonsense():
    with pytest.raises(ValueError):
        decode_step(H100_SXM, LLAMA_31_8B, batch=0, context=0)


def test_dense_model_critical_batch_is_the_hardware_one():
    assert model_critical_batch(H100_SXM, LLAMA_31_8B) == math.ceil(critical_batch(H100_SXM))


def test_a_mixture_of_experts_stays_memory_bound_far_longer():
    # Each sequence adds compute for 2 of Mixtral's 8 experts, but until all 8
    # are in use it also adds weight traffic.
    dense = model_critical_batch(H200_SXM, LLAMA_31_70B, "fp8")
    moe = model_critical_batch(H200_SXM, MIXTRAL_8X7B, "fp8")
    assert dense == 207
    assert moe == 754
    deepseek = model_critical_batch(H200_SXM, DEEPSEEK_V3, "fp8")
    assert deepseek > 3000
    step = decode_step(H200_SXM, DEEPSEEK_V3, batch=deepseek - 1, context=0, dtype="fp8")
    assert step.bound == "memory"


def test_moe_decode_at_batch_one_reads_only_the_active_experts():
    step = decode_step(H100_SXM, MIXTRAL_8X7B, batch=1, context=0)
    assert step.weight_bytes == pytest.approx(MIXTRAL_8X7B.active_matmul_params * 2)
    assert step.flops == pytest.approx(2 * MIXTRAL_8X7B.active_matmul_params)


def test_mla_attention_flops_use_the_latent_width():
    # Absorbed MLA: (512 + 64) multiply-adds for the scores and 512 for the
    # values, per head and position.
    assert DEEPSEEK_V3.attention_flops_per_token(1) == 2 * 61 * 128 * (2 * 512 + 64)
