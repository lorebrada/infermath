"""Roofline bounds for transformer decoding.

During decoding every step produces one token per sequence in the batch. A step
has to read all the weights once (they are shared by the batch) and each
sequence's KV cache (not shared), and it does about two FLOPs per weight per
sequence plus the attention work. The step can finish no sooner than the larger
of the two times

    compute time = FLOPs / peak FLOP/s
    memory time  = bytes / peak bandwidth

so the results here are lower bounds on time and upper bounds on throughput.
Real kernels reach a fraction of both peaks, and the fraction differs between
the two, so treat the bounds as a ceiling and the crossover point as a
first estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import Accelerator, bytes_per_element
from .models import Transformer


def critical_batch(acc: Accelerator, dtype: str = "bf16") -> float:
    """Batch size at which weight reads and weight FLOPs take equal time.

    Per weight, a step reads ``b`` bytes and does ``2 * batch`` FLOPs, so the
    two times are equal at ``batch = P * b / (2 * W)`` for peak FLOP/s ``P``
    and bandwidth ``W``. Below it decoding is memory-bound and a larger batch
    is nearly free; above it each extra sequence costs compute.

    The value does not depend on precision when the hardware doubles its FLOP
    rate each time the element size halves, which holds for BF16 and FP8 on
    the accelerators listed here. KV-cache reads are ignored, so at long
    contexts the real crossover is later or never.
    """
    return acc.peak_flops(dtype) * bytes_per_element(dtype) / (2.0 * acc.memory_bandwidth)


def model_critical_batch(acc: Accelerator, model: Transformer, dtype: str = "bf16") -> int:
    """The smallest batch at which a decode step of ``model`` is compute-bound,
    KV-cache traffic and attention ignored.

    For a dense model this is [`critical_batch`] rounded up. For a mixture of
    experts it is much larger: each extra sequence adds compute for only its
    active experts, but up to the point where every expert is in use it also
    adds weight traffic, so the memory time keeps growing with the batch.
    """
    per_token = model.linear_flops_per_token()

    def compute_bound(b: int) -> bool:
        compute = b * per_token / acc.peak_flops(dtype)
        return compute >= model.weight_bytes_read(b, dtype) / acc.memory_bandwidth

    hi = 1
    while not compute_bound(hi):
        hi *= 2
        if hi > 1 << 30:
            raise ValueError("never compute-bound")
    lo = hi // 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if compute_bound(mid):
            hi = mid
        else:
            lo = mid
    return hi


@dataclass(frozen=True)
class DecodeStep:
    batch: int
    context: int
    tp: int
    flops: float
    weight_bytes: float
    kv_bytes: float
    compute_time: float
    memory_time: float

    @property
    def time(self) -> float:
        """Lower bound on the time of one decode step, in seconds."""
        return max(self.compute_time, self.memory_time)

    @property
    def bound(self) -> str:
        return "compute" if self.compute_time >= self.memory_time else "memory"

    @property
    def tokens_per_second(self) -> float:
        """Upper bound on generated tokens per second, over the whole batch."""
        return self.batch / self.time

    @property
    def per_sequence_tokens_per_second(self) -> float:
        return 1.0 / self.time


def decode_step(
    acc: Accelerator,
    model: Transformer,
    batch: int,
    context: int,
    *,
    dtype: str = "bf16",
    kv_dtype: str | None = None,
    tp: int = 1,
) -> DecodeStep:
    """Roofline bound for one decode step.

    ``context`` is the number of cached tokens each sequence attends to. The
    weight traffic counts the matmul weights: the embedding table is only read
    one row per token, which is negligible. For a mixture of experts it counts
    the experts the batch is expected to use (see ``MoE.expected_experts``). With
    tensor parallelism over ``tp`` devices, weights, KV cache and FLOPs are
    split evenly and the time of the communication between devices is ignored.
    """
    if batch < 1 or context < 0 or tp < 1:
        raise ValueError("batch and tp must be at least 1 and context non-negative")
    kv_dtype = kv_dtype or dtype
    flops = batch * (model.linear_flops_per_token() + model.attention_flops_per_token(context))
    weight_bytes = model.weight_bytes_read(batch, dtype)
    kv_bytes = batch * context * model.kv_bytes_per_token(kv_dtype)
    compute_time = flops / (tp * acc.peak_flops(dtype))
    memory_time = (weight_bytes + kv_bytes) / (tp * acc.memory_bandwidth)
    return DecodeStep(
        batch=batch,
        context=context,
        tp=tp,
        flops=flops,
        weight_bytes=weight_bytes,
        kv_bytes=kv_bytes,
        compute_time=compute_time,
        memory_time=memory_time,
    )


def prefill_flops(model: Transformer, prompt_tokens: int) -> float:
    """FLOPs to process a prompt of ``prompt_tokens`` tokens with causal
    attention: token ``i`` attends to ``i`` positions (itself and the ones
    before it), so the attention term sums to ``n (n + 1) / 2`` positions."""
    n = prompt_tokens
    linear = n * model.linear_flops_per_token()
    attention = model.attention_flops_per_token(1) * n * (n + 1) / 2
    return linear + attention


def prefill_time(
    acc: Accelerator, model: Transformer, prompt_tokens: int, *, dtype: str = "bf16", tp: int = 1
) -> float:
    """Lower bound on time to first token: prefill is compute-bound for any
    prompt longer than the critical batch, so the bound is FLOPs over peak."""
    return prefill_flops(model, prompt_tokens) / (tp * acc.peak_flops(dtype))
