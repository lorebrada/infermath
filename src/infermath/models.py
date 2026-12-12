"""Model shapes.

Only the numbers inference cost depends on: layer count, widths, attention
heads and vocabulary. The parameter count is computed from these, not copied,
so the shapes can be checked against the published total.

All models here are decoder-only transformers with RMSNorm, rotary position
embeddings (no learned position table) and a SwiGLU feed-forward block, which
has three weight matrices (gate, up and down) instead of two.

Two variations matter for serving. In a mixture of experts ([`MoE`]) the
feed-forward block is replaced by many smaller ones, and a router sends each
token to a few of them: the model has far more weights than any one token
uses. Multi-head latent attention ([`MLA`]) caches one compressed vector per
token and layer instead of a key and a value per head.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .hardware import bytes_per_element


@dataclass(frozen=True)
class MoE:
    """A mixture-of-experts feed-forward block.

    Each MoE layer has ``n_experts`` SwiGLU experts of width ``d_expert``, and a
    router (a ``d_model x n_experts`` matrix) picks ``top_k`` of them for every
    token. ``n_shared`` further experts of the same width see every token.
    """

    n_experts: int
    top_k: int
    d_expert: int
    n_shared: int = 0
    #: Leading layers that keep a dense FFN of width ``d_ff`` (DeepSeek-V3 has 3).
    dense_layers: int = 0
    #: A per-expert bias on the router scores (DeepSeek-V3's load-balancing bias).
    router_bias: bool = False

    def expected_experts(self, tokens: float) -> float:
        """Distinct routed experts per layer that ``tokens`` tokens use.

        If each token picks ``k`` of ``n`` experts uniformly at random, an
        expert is missed by one token with probability ``1 - k/n``, so ``t``
        tokens use ``n (1 - (1 - k/n)^t)`` experts on average. Real routers are
        not uniform: popular experts are shared more, so fewer distinct experts
        are read and this is an upper bound on weight traffic at a given batch.
        """
        if tokens <= 0:
            return 0.0
        return self.n_experts * (1.0 - (1.0 - self.top_k / self.n_experts) ** tokens)


@dataclass(frozen=True)
class MLA:
    """Multi-head latent attention (DeepSeek-V2, 2024).

    Keys and values are projected down to one latent vector of
    ``kv_lora_rank`` per token, plus a rotary key of ``qk_rope_head_dim``
    shared by all heads, and only those two are cached. Queries go through a
    low-rank projection of ``q_lora_rank`` too. Each head attends with
    ``qk_nope_head_dim + qk_rope_head_dim`` dimensions and returns
    ``v_head_dim``.
    """

    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int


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
    #: Total parameters of the published checkpoint, where it gives an exact
    #: count. None when only rounded figures are published.
    published_params: int | None
    #: Where the configuration comes from.
    source: str
    #: Per-head RMSNorm on queries and keys (Qwen3), ``head_dim`` weights each.
    qk_norm: bool = False
    moe: MoE | None = None
    mla: MLA | None = None
    #: (total, active) parameters in billions, as rounded on the model's page.
    reported_billions: tuple[float, float] | None = None

    @property
    def attention_params_per_layer(self) -> int:
        if self.mla is not None:
            a = self.mla
            qk = a.qk_nope_head_dim + a.qk_rope_head_dim
            if a.q_lora_rank:
                q = self.d_model * a.q_lora_rank + a.q_lora_rank + a.q_lora_rank * self.n_heads * qk
            else:
                q = self.d_model * self.n_heads * qk
            kv_down = self.d_model * (a.kv_lora_rank + a.qk_rope_head_dim) + a.kv_lora_rank
            kv_up = a.kv_lora_rank * self.n_heads * (a.qk_nope_head_dim + a.v_head_dim)
            o = self.n_heads * a.v_head_dim * self.d_model
            return q + kv_down + kv_up + o
        q = self.d_model * self.n_heads * self.head_dim
        kv = 2 * self.d_model * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * self.d_model
        norms = 2 * self.head_dim if self.qk_norm else 0
        return q + kv + o + norms

    @property
    def mlp_params_per_layer(self) -> int:
        """A dense SwiGLU block."""
        return 3 * self.d_model * self.d_ff

    @property
    def expert_params(self) -> int:
        """One expert of the MoE block; 0 for a dense model."""
        return 3 * self.d_model * self.moe.d_expert if self.moe else 0

    @property
    def moe_layers(self) -> int:
        return self.n_layers - self.moe.dense_layers if self.moe else 0

    @property
    def moe_params_per_layer(self) -> int:
        """All experts, shared ones included, the router and its bias."""
        m = self.moe
        if m is None:
            return 0
        router = self.d_model * m.n_experts + (m.n_experts if m.router_bias else 0)
        return (m.n_experts + m.n_shared) * self.expert_params + router

    @property
    def params(self) -> int:
        """Total parameters, computed from the shape."""
        embedding = self.vocab_size * self.d_model
        lm_head = 0 if self.tied_embeddings else self.vocab_size * self.d_model
        norms = (2 * self.n_layers + 1) * self.d_model
        dense = self.n_layers - self.moe_layers
        blocks = (
            self.n_layers * self.attention_params_per_layer
            + dense * self.mlp_params_per_layer
            + self.moe_layers * self.moe_params_per_layer
        )
        return embedding + lm_head + blocks + norms

    @property
    def active_params(self) -> int:
        """Parameters one token uses: the total minus the routed experts it
        skips. This counts the embedding table, as model pages do when they
        report active parameters."""
        if self.moe is None:
            return self.params
        skipped = self.moe.n_experts - self.moe.top_k
        return self.params - self.moe_layers * skipped * self.expert_params

    @property
    def matmul_params(self) -> int:
        """Parameters that take part in a matrix multiply, all experts included.

        The input embedding is a table lookup, not a matmul, and the norm
        weights and router bias are elementwise. The output projection is a
        matmul whether or not it shares its weights with the embedding.
        """
        table = self.vocab_size * self.d_model
        lm_head = 0 if self.tied_embeddings else table
        blocks = self.params - table - lm_head - (2 * self.n_layers + 1) * self.d_model
        elementwise = 0
        if self.mla is not None:
            elementwise += self.n_layers * (self.mla.kv_lora_rank + self.mla.q_lora_rank)
        if self.qk_norm:
            elementwise += self.n_layers * 2 * self.head_dim
        if self.moe is not None and self.moe.router_bias:
            elementwise += self.moe_layers * self.moe.n_experts
        return blocks - elementwise + table

    @property
    def active_matmul_params(self) -> int:
        """Matmul parameters one token uses: the arithmetic per token is twice this."""
        if self.moe is None:
            return self.matmul_params
        skipped = self.moe.n_experts - self.moe.top_k
        return self.matmul_params - self.moe_layers * skipped * self.expert_params

    def weight_bytes(self, dtype: str = "bf16") -> float:
        return self.params * bytes_per_element(dtype)

    def weight_bytes_read(self, tokens: int, dtype: str = "bf16") -> float:
        """Matmul weights a step over ``tokens`` tokens reads, each once.

        A dense model reads all of them whatever the batch. A mixture of
        experts reads the shared weights and only the routed experts some token
        uses, which [`MoE.expected_experts`] estimates.
        """
        if self.moe is None:
            return self.matmul_params * bytes_per_element(dtype)
        unused = self.moe.n_experts - self.moe.expected_experts(tokens)
        read = self.matmul_params - self.moe_layers * unused * self.expert_params
        return read * bytes_per_element(dtype)

    def kv_bytes_per_token(self, dtype: str = "bf16") -> float:
        """One key and one value vector per KV head, per layer; with MLA, one
        latent vector and one shared rotary key per layer."""
        if self.mla is not None:
            width = self.mla.kv_lora_rank + self.mla.qk_rope_head_dim
            return self.n_layers * width * bytes_per_element(dtype)
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * bytes_per_element(dtype)

    def linear_flops_per_token(self) -> float:
        """2 FLOPs (a multiply and an add) per matmul weight the token uses."""
        return 2.0 * self.active_matmul_params

    def attention_flops_per_token(self, context: int) -> float:
        """FLOPs of ``QK^T`` and ``softmax(..) V`` for one new token that
        attends to ``context`` positions: two matrix-vector products of
        ``n_heads * head_dim * context`` multiply-adds each, per layer.

        With MLA, decoding attends over the cached latent vectors directly, the
        up-projections being folded into the query and output (the "absorbed"
        form): scores take ``kv_lora_rank + qk_rope_head_dim`` multiply-adds per
        head and position, and values ``kv_lora_rank``.
        """
        if self.mla is not None:
            per_head = 2 * self.mla.kv_lora_rank + self.mla.qk_rope_head_dim
            return 2.0 * self.n_layers * self.n_heads * per_head * context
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

MIXTRAL_8X7B = Transformer(
    key="mixtral-8x7b",
    name="Mixtral 8x7B v0.1",
    n_layers=32,
    d_model=4096,
    n_heads=32,
    n_kv_heads=8,
    head_dim=128,
    d_ff=14336,
    vocab_size=32000,
    tied_embeddings=False,
    published_params=None,
    source="https://huggingface.co/mistralai/Mixtral-8x7B-v0.1 (config.json)",
    moe=MoE(n_experts=8, top_k=2, d_expert=14336),
    reported_billions=(46.7, 12.9),
)

QWEN3_30B_A3B = Transformer(
    key="qwen3-30b-a3b",
    name="Qwen3 30B-A3B",
    n_layers=48,
    d_model=2048,
    n_heads=32,
    n_kv_heads=4,
    head_dim=128,
    d_ff=6144,
    vocab_size=151936,
    tied_embeddings=False,
    published_params=None,
    source="https://huggingface.co/Qwen/Qwen3-30B-A3B (config.json)",
    qk_norm=True,
    moe=MoE(n_experts=128, top_k=8, d_expert=768),
    reported_billions=(30.5, 3.3),
)

DEEPSEEK_V3 = Transformer(
    key="deepseek-v3",
    name="DeepSeek-V3",
    n_layers=61,
    d_model=7168,
    n_heads=128,
    n_kv_heads=128,
    head_dim=128,
    d_ff=18432,
    vocab_size=129280,
    tied_embeddings=False,
    published_params=None,
    source="https://huggingface.co/deepseek-ai/DeepSeek-V3 (config.json; the main model, "
    "without the multi-token prediction module)",
    moe=MoE(n_experts=256, top_k=8, d_expert=2048, n_shared=1, dense_layers=3, router_bias=True),
    mla=MLA(
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    ),
    reported_billions=(671, 37),
)

MODELS: Mapping[str, Transformer] = {
    m.key: m
    for m in (
        LLAMA_2_7B,
        MISTRAL_7B,
        LLAMA_31_8B,
        LLAMA_31_70B,
        MIXTRAL_8X7B,
        QWEN3_30B_A3B,
        DEEPSEEK_V3,
    )
}


def get_model(key: str) -> Transformer:
    try:
        return MODELS[key]
    except KeyError:
        known = ", ".join(MODELS)
        raise KeyError(f"unknown model {key!r}; known: {known}") from None
