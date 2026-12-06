"""KV-cache sizing: how much memory a context takes, and how many tokens fit."""

from __future__ import annotations

import math

from .hardware import Accelerator, bytes_per_element
from .models import Transformer


def kv_cache_bytes(model: Transformer, tokens: int, dtype: str = "bf16") -> float:
    """Bytes of KV cache for ``tokens`` cached tokens (summed over sequences)."""
    return tokens * model.kv_bytes_per_token(dtype)


def max_cached_tokens(
    acc: Accelerator,
    model: Transformer,
    *,
    tp: int = 1,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    memory_fraction: float = 0.9,
) -> int:
    """Tokens of KV cache that fit next to the weights on ``tp`` devices.

    ``memory_fraction`` is the share of device memory the serving framework is
    allowed to use (vLLM's ``gpu_memory_utilization`` defaults to 0.9).
    Activations and framework overhead are not modelled, so the result is an
    upper bound.
    """
    if not 0 < memory_fraction <= 1:
        raise ValueError("memory_fraction must be in (0, 1]")
    budget = tp * acc.memory_bytes * memory_fraction - model.params * bytes_per_element(
        weight_dtype
    )
    if budget <= 0:
        return 0
    return math.floor(budget / model.kv_bytes_per_token(kv_dtype))


def max_batch(
    acc: Accelerator,
    model: Transformer,
    context: int,
    *,
    tp: int = 1,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    memory_fraction: float = 0.9,
) -> int:
    """Sequences of ``context`` tokens each that fit in the KV-cache budget."""
    if context < 1:
        raise ValueError("context must be at least 1")
    tokens = max_cached_tokens(
        acc,
        model,
        tp=tp,
        weight_dtype=weight_dtype,
        kv_dtype=kv_dtype,
        memory_fraction=memory_fraction,
    )
    return tokens // context
