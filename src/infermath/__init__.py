"""Back-of-the-envelope LLM inference math."""

from .cost import cost_per_million_tokens
from .hardware import ACCELERATORS, Accelerator, UnsupportedPrecision, get_accelerator
from .kvcache import kv_cache_bytes, max_batch, max_cached_tokens
from .models import MODELS, Transformer, get_model
from .roofline import DecodeStep, critical_batch, decode_step, prefill_flops, prefill_time

__all__ = [
    "ACCELERATORS",
    "MODELS",
    "Accelerator",
    "DecodeStep",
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
    "prefill_flops",
    "prefill_time",
]

__version__ = "0.1.0"
