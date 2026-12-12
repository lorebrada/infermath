"""Back-of-the-envelope LLM inference math."""

from .cost import cost_per_million_tokens
from .hardware import ACCELERATORS, Accelerator, UnsupportedPrecision, get_accelerator
from .kvcache import kv_cache_bytes, max_batch, max_cached_tokens
from .models import MLA, MODELS, MoE, Transformer, get_model
from .roofline import (
    DecodeStep,
    critical_batch,
    decode_step,
    model_critical_batch,
    prefill_flops,
    prefill_time,
)

__all__ = [
    "ACCELERATORS",
    "MLA",
    "MODELS",
    "Accelerator",
    "DecodeStep",
    "MoE",
    "Transformer",
    "UnsupportedPrecision",
    "cost_per_million_tokens",
    "critical_batch",
    "decode_step",
    "get_accelerator",
    "get_model",
    "kv_cache_bytes",
    "max_batch",
    "max_cached_tokens",
    "model_critical_batch",
    "prefill_flops",
    "prefill_time",
]

__version__ = "0.2.0"
