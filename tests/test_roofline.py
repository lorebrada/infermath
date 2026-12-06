import math

import pytest

from infermath.hardware import A100_SXM_80GB, ACCELERATORS, H100_SXM, H200_SXM, MI300X
from infermath.models import LLAMA_31_8B, LLAMA_31_70B
from infermath.roofline import critical_batch, decode_step, prefill_flops, prefill_time


def test_critical_batch_values():
    assert critical_batch(H100_SXM, "bf16") == pytest.approx(989.5 / 3.35)  # 295.4
    assert critical_batch(H200_SXM, "bf16") == pytest.approx(989.5 / 4.8)  # 206.1
    assert critical_batch(A100_SXM_80GB, "bf16") == pytest.approx(312 / 2.039)  # 153.0
    assert critical_batch(MI300X, "bf16") == pytest.approx(1307.4 / 5.3)  # 246.7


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
