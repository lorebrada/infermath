# infermath

[![CI](https://github.com/lorebrada/infermath/actions/workflows/ci.yml/badge.svg)](https://github.com/lorebrada/infermath/actions/workflows/ci.yml)

Back-of-the-envelope math for serving LLMs: how fast one decode step can possibly be, at what batch size decoding stops being limited by memory bandwidth, how much KV cache a context needs and how many fit on a GPU, and what that means per million tokens. It covers dense models, mixtures of experts and multi-head latent attention. Pure Python, no dependencies.

Every result is a bound computed from datasheet peaks: times are lower bounds and throughputs upper bounds. They tell you where the ceiling is and which resource you hit first, not what a serving engine will measure.

## Install

```
pip install git+https://github.com/lorebrada/infermath
```

## Examples

```
$ infermath gpus
key            memory  bandwidth       bf16 dense        fp8 dense         fp4 dense  B* (bf16)
-------------  ------  ---------  ---------------  ---------------  ----------------  ---------
a100-sxm-80gb   80 GB  2.04 TB/s    312.0 TFLOP/s                -                 -      153.0
h100-sxm        80 GB  3.35 TB/s    989.5 TFLOP/s  1,979.0 TFLOP/s                 -      295.4
h200-sxm       141 GB  4.80 TB/s    989.5 TFLOP/s  1,979.0 TFLOP/s                 -      206.1
mi300x         192 GB  5.30 TB/s  1,307.4 TFLOP/s  2,614.9 TFLOP/s                 -      246.7
b200           180 GB  7.70 TB/s  2,250.0 TFLOP/s  4,500.0 TFLOP/s   9,000.0 TFLOP/s      292.2
mi355x         288 GB  8.00 TB/s  2,516.6 TFLOP/s  5,033.2 TFLOP/s  10,066.3 TFLOP/s      314.6
```

```
$ infermath models
key              params   active  layers       attention  KV per token (bf16)
-------------  --------  -------  ------  --------------  -------------------
llama-2-7b       6.74 B   6.74 B      32     32/32 heads            512.0 KiB
mistral-7b       7.24 B   7.24 B      32      32/8 heads            128.0 KiB
llama-3.1-8b     8.03 B   8.03 B      32      32/8 heads            128.0 KiB
llama-3.1-70b   70.55 B  70.55 B      80      64/8 heads            320.0 KiB
mixtral-8x7b    46.70 B  12.88 B      32      32/8 heads            128.0 KiB
qwen3-30b-a3b   30.53 B   3.35 B      48      32/4 heads             96.0 KiB
deepseek-v3    671.03 B  37.55 B      61  MLA, 128 heads             68.6 KiB
```

```
$ infermath kv --model llama-3.1-70b --context 32768 --gpu h100-sxm --tp 4
Llama 3.1 70B, bf16 KV cache
  per token:   327,680 bytes
  1 x 32,768 tokens: 10.00 GiB
  fits on 4 x h100-sxm: 448,280 tokens, 13 sequences of 32,768 (bf16 weights, 90% of memory)
```

```
$ infermath decode --gpu h100-sxm --model llama-3.1-70b --batch 64 --context 4096 --tp 4 --price 2.5 --prompt 2000
Llama 3.1 70B on 4 x NVIDIA H100 SXM, bf16 weights, batch 64, context 4,096
  compute time     2.421 ms
  memory time     16.784 ms   (weights 129.46 GiB, KV 80.00 GiB)
  step >=         16.784 ms, memory-bound
  throughput <= 3,813 tokens/s (59.6 per sequence)
  cost >=       $0.7285 per million output tokens at $2.5/h
  prefill of 2,000 tokens >= 71.6 ms
```

At batch 64 the KV cache is already 80 GiB, more than half of what each step reads, so adding sequences raises memory time almost as fast as it raises throughput.

The same functions are available from Python:

```python
from infermath import critical_batch, decode_step, get_accelerator, get_model

h100 = get_accelerator("h100-sxm")
step = decode_step(h100, get_model("llama-3.1-8b"), batch=32, context=2048)
print(step.bound, step.tokens_per_second)
```

## The math

**One decode step.** Each step generates one token for each of the $B$ sequences in the batch. For a model with $N$ matmul weights of $b$ bytes each, a step does about $2NB$ FLOPs (a multiply and an add per weight per sequence) and reads $Nb$ bytes of weights, once for the whole batch. Attention adds $4 L h d S$ FLOPs per sequence for $L$ layers, $h$ query heads of dimension $d$ and context $S$, and reads the sequence's KV cache, $S \cdot k$ bytes where $k$ is the cache size per token. With peak compute $P$ and bandwidth $W$:

$$t_\text{step} \ge \max\left(\frac{B\,(2N + 4LhdS)}{P},\ \frac{Nb + BSk}{W}\right)$$

**Critical batch.** Ignoring attention, the two terms are equal when

$$B^* = \frac{P\,b}{2W}$$

Below $B^*$, a step costs the time to stream the weights and extra sequences are nearly free. Above it, every sequence costs compute. On an H100 SXM, $B^* = 989.5 \times 10^{12} \cdot 2 / (2 \cdot 3.35 \times 10^{12}) \approx 295$.

**$B^*$ does not depend on precision.** FP8 tensor cores run twice as fast as BF16 ones, and an FP8 weight is half the size, so $P\,b$ is unchanged. Lower precision makes decoding faster at every batch size, but it does not move the batch size at which compute takes over. The test suite checks this for every accelerator listed. What does move $B^*$ is bandwidth: the H200 has the H100's compute and 43% more bandwidth, so its $B^*$ is 206.

**KV cache.** Per token, every layer stores one key and one value vector for each KV head:

$$k = 2\,L\,h_{kv}\,d\,b_{kv}$$

For Llama 3.1 70B in BF16 that is $2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680$ bytes, so a 32k context is exactly 10 GiB. Grouped-query attention is why this is affordable: Llama 2 7B has one KV head per query head, and its cache is 4 times larger per token than Llama 3.1 8B's.

**How many tokens fit.** With $n$ devices of memory $M$, a usable fraction $f$ (vLLM's default is 0.9) and weights in $b_w$ bytes, the cache can hold $\lfloor (n M f - N_\text{total} b_w) / k \rfloor$ tokens. Activations and framework overhead are not counted.

**Cost.** At a price of $c$ dollars per device-hour on $n$ devices and a throughput of $T$ tokens per second, a million tokens cost $c\,n \cdot 10^6 / (3600\,T)$. With the throughput bound above, this is the least any deployment can pay on that hardware at that price.

**Prefill.** A prompt of $n$ tokens takes about $2Nn$ FLOPs plus causal attention, where token $i$ attends to $i$ positions, for $4Lhd \cdot n(n+1)/2$ more. Prefill of more than a few hundred tokens is compute-bound, so the bound on time to first token is FLOPs over peak.

**Mixtures of experts.** An MoE layer has $E$ experts and sends each token to $k$ of them. Compute per token follows the active parameters, but the weights a step reads depend on how many distinct experts the batch touches. If each token picks its $k$ experts uniformly at random, $B$ tokens touch on average

$$E\left(1 - \left(1 - \frac{k}{E}\right)^B\right)$$

experts per layer: $k$ at batch 1, nearly all of them after a few hundred tokens. So the memory time keeps growing with the batch until every expert is in use, and the batch at which decoding becomes compute-bound moves far out. With FP8 weights on an H200 (`infermath bstar --gpu h200-sxm --model ... --dtype fp8`) it comes out as:

| Model | Total | Active | Compute-bound from batch |
|---|---|---|---|
| Llama 3.1 70B | 70.6B | 70.6B | 207 |
| Mixtral 8x7B | 46.7B | 12.9B | 754 |
| Qwen3 30B-A3B | 30.5B | 3.4B | 2,049 |
| DeepSeek-V3 | 671B | 37.6B | 3,772 |

DeepSeek-V3 at batch 1 reads 34 GiB of FP8 weights per step on 8 H200s. At batch 256 it reads 624 GiB, almost every expert. Real routers are not uniform: popular experts are shared by more tokens, so fewer distinct experts are read, and the formula is an upper bound on weight traffic at a given batch.

**Multi-head latent attention.** DeepSeek-V2 and V3 do not cache keys and values per head. Each layer caches one latent vector of $r = 512$ and one rotary key of $d_R = 64$ shared by all heads:

$$k = L\,(r + d_R)\,b_{kv}$$

That is 70,272 bytes per token in BF16 for DeepSeek-V3, less than a quarter of Llama 3.1 70B's 327,680. With FP8 weights and cache on 8 H200s, DeepSeek-V3 fits 298 sequences of 32k tokens next to its 671B weights. Llama 3.1 70B fits 175. The cost moves to compute: decoding attends over the latents directly, with the up-projections folded into the query and output. That takes $2(2r + d_R)$ FLOPs per head and position, 2,176, against $4d = 512$ for a 128-dimensional head of standard attention.

## Sources

| Accelerator | Numbers | Source |
|---|---|---|
| NVIDIA A100 80GB SXM | 312 TFLOP/s BF16 dense, 2,039 GB/s, 80 GB | [NVIDIA A100 page](https://www.nvidia.com/en-us/data-center/a100/) |
| NVIDIA H100 SXM | 1,979 TFLOP/s BF16 and 3,958 FP8 with sparsity, halved; 3.35 TB/s; 80 GB | [NVIDIA H100 page](https://www.nvidia.com/en-us/data-center/h100/) |
| NVIDIA H200 SXM | Same compute as H100; 4.8 TB/s; 141 GB | [NVIDIA H200 page](https://www.nvidia.com/en-us/data-center/h200/) |
| AMD Instinct MI300X | 1,307.4 TFLOP/s BF16 and 2,614.9 FP8 dense; 5.3 TB/s; 192 GB | [AMD MI300X data sheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf) |
| NVIDIA B200 (HGX) | 4.5 PFLOP/s BF16, 9 FP8 and 18 FP4 with sparsity, halved; 7.7 TB/s; 180 GB | [Lenovo's HGX B200 product guide](https://lenovopress.lenovo.com/lp2226.pdf), per GPU. NVIDIA's [HGX B200 summary](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf) gives the board totals (36 PFLOP/s BF16 sparse, up to 62 TB/s for eight). |
| AMD Instinct MI355X | 2,516.6 TFLOP/s BF16, 5,033.2 FP8 and 10,066.3 FP4 dense; 8 TB/s; 288 GB | [AMD MI355X brochure](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf) |

NVIDIA's Hopper and Blackwell datasheets print tensor-core peaks with 2:4 structured sparsity and say in a footnote that dense figures are half. The code stores the printed figure and the dense one in separate fields and only ever computes with the dense one: comparing a sparse peak on one chip with a dense peak on another is an easy way to be off by 2x.

Model shapes come from each model's `config.json`. The parameter count is computed from the shape, not copied, and a test checks it against the checkpoint: 8,030,261,248 for Llama 3.1 8B, 70,553,706,496 for Llama 3.1 70B, 7,241,732,096 for Mistral 7B and 6,738,415,616 for Llama 2 7B. The mixtures of experts only publish rounded figures, so the test checks the computed total and active counts against them to the last digit given:

- Mixtral 8x7B: 46.7B and 12.9B, from [Mistral's announcement](https://mistral.ai/news/mixtral-of-experts/).
- Qwen3 30B-A3B: 30.5B and 3.3B, from its [model card](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507). The active count computes to 3.35B; the card truncates it.
- DeepSeek-V3: 671B and 37B, from its [README](https://github.com/deepseek-ai/DeepSeek-V3). The computed total is 671,026,419,200 for the main model, without the 14B multi-token prediction module that makes the checkpoint 685B.

## What it leaves out

Kernels do not reach peak: well-tuned matmuls get a large fraction of peak FLOP/s, and decode attention gets a fraction of peak bandwidth, and the two fractions differ. Communication between devices is ignored, under tensor parallelism and under the expert parallelism large mixtures of experts are usually served with. Expert routing is assumed uniform and independent from token to token. Speculative decoding, prefix caching and the scheduling of prefill and decode on the same device are not modelled. Each of these changes the answer; the bounds tell you how far from the physical limit a measured number is.

## Development

```
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## License

MIT
