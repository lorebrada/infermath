"""Model shapes.

Only the numbers inference cost depends on: layer count, widths, attention
heads and vocabulary. The parameter count is computed from these, not copied,
so the shapes can be checked against the published total.

All models here are decoder-only transformers with RMSNorm, rotary position
embeddings (no learned position table) and a SwiGLU feed-forward block, which
has three weight matrices (gate, up and down) instead of two.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .hardware import bytes_per_element


@dataclass(frozen=True)
class Transformer:
    key: str
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    tied_embeddings: bool
    #: Total parameters as reported for the published checkpoint.
    published_params: int
    #: Where the configuration comes from.
    source: str

    @property
    def attention_params_per_layer(self) -> int:
        q = self.d_model * self.n_heads * self.head_dim
        kv = 2 * self.d_model * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * self.d_model
        return q + kv + o

    @property
    def mlp_params_per_layer(self) -> int:
        return 3 * self.d_model * self.d_ff

    @property
    def params(self) -> int:
        """Total parameters, computed from the shape."""
        embedding = self.vocab_size * self.d_model
        lm_head = 0 if self.tied_embeddings else self.vocab_size * self.d_model
        norms = (2 * self.n_layers + 1) * self.d_model
        blocks = self.n_layers * (self.attention_params_per_layer + self.mlp_params_per_layer)
        return embedding + lm_head + blocks + norms

    @property
    def matmul_params(self) -> int:
        """Parameters that take part in a matrix multiply for every token.

        The input embedding is a table lookup, not a matmul, and the norm
        weights are elementwise. The output projection is a matmul whether or
        not it shares its weights with the embedding.
        """
        blocks = self.n_layers * (self.attention_params_per_layer + self.mlp_params_per_layer)
        return blocks + self.vocab_size * self.d_model

    def weight_bytes(self, dtype: str = "bf16") -> float:
        return self.params * bytes_per_element(dtype)

    def kv_bytes_per_token(self, dtype: str = "bf16") -> float:
        """One key and one value vector per KV head, per layer."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * bytes_per_element(dtype)

    def linear_flops_per_token(self) -> float:
        """2 FLOPs (a multiply and an add) per matmul weight."""
        return 2.0 * self.matmul_params

    def attention_flops_per_token(self, context: int) -> float:
        """FLOPs of ``QK^T`` and ``softmax(..) V`` for one new token that
        attends to ``context`` positions: two matrix-vector products of
        ``n_heads * head_dim * context`` multiply-adds each, per layer."""
        return 4.0 * self.n_layers * self.n_heads * self.head_dim * context


LLAMA_31_8B = Transformer(
    key="llama-3.1-8b",
    name="Llama 3.1 8B",
    n_layers=32,
    d_model=4096,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    d_ff=14336,
    vocab_size=128256,
    tied_embeddings=False,
    published_params=8_030_261_248,
    source="https://huggingface.co/meta-llama/Llama-3.1-8B (config.json)",
)

LLAMA_31_70B = Transformer(
    key="llama-3.1-70b",
    name="Llama 3.1 70B",
    n_layers=80,
    d_model=8192,
    n_heads=64,
    n_kv_heads=8,
    head_dim=128,
    d_ff=28672,
    vocab_size=128256,
    tied_embeddings=False,
    published_params=70_553_706_496,
    source="https://huggingface.co/meta-llama/Llama-3.1-70B (config.json)",
)

MISTRAL_7B = Transformer(
    key="mistral-7b",
    name="Mistral 7B v0.1",
    n_layers=32,
    d_model=4096,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    d_ff=14336,
    vocab_size=32000,
    tied_embeddings=False,
    published_params=7_241_732_096,
    source="https://huggingface.co/mistralai/Mistral-7B-v0.1 (config.json)",
)

LLAMA_2_7B = Transformer(
    key="llama-2-7b",
    name="Llama 2 7B",
    n_layers=32,
    d_model=4096,
    n_heads=32,
    n_kv_heads=32,
    head_dim=128,
    d_ff=11008,
    vocab_size=32000,
    tied_embeddings=False,
    published_params=6_738_415_616,
    source="https://huggingface.co/meta-llama/Llama-2-7b-hf (config.json)",
)

MODELS: Mapping[str, Transformer] = {
    m.key: m for m in (LLAMA_2_7B, MISTRAL_7B, LLAMA_31_8B, LLAMA_31_70B)
}


def get_model(key: str) -> Transformer:
    try:
        return MODELS[key]
    except KeyError:
        known = ", ".join(MODELS)
        raise KeyError(f"unknown model {key!r}; known: {known}") from None
