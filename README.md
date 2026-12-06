# infermath

[![CI](https://github.com/lorebrada/infermath/actions/workflows/ci.yml/badge.svg)](https://github.com/lorebrada/infermath/actions/workflows/ci.yml)

Back-of-the-envelope math for serving LLMs: how fast one decode step can possibly be, at what batch size decoding stops being limited by memory bandwidth, how much KV cache a context needs and how many fit on a GPU, and what that means per million tokens. Pure Python, no dependencies.

Every result is a bound computed from datasheet peaks: times are lower bounds and throughputs upper bounds. They tell you where the ceiling is and which resource you hit first, not what a serving engine will measure.

## Install

```
pip install git+https://github.com/lorebrada/infermath
```

## Examples

```
$ infermath gpus
key            memory  bandwidth       bf16 dense        fp8 dense  B* (bf16)
-------------  ------  ---------  ---------------  ---------------  ---------
a100-sxm-80gb   80 GB  2.04 TB/s    312.0 TFLOP/s                -      153.0
h100-sxm        80 GB  3.35 TB/s    989.5 TFLOP/s  1,979.0 TFLOP/s      295.4
h200-sxm       141 GB  4.80 TB/s    989.5 TFLOP/s  1,979.0 TFLOP/s      206.1
mi300x         192 GB  5.30 TB/s  1,307.4 TFLOP/s  2,614.9 TFLOP/s      246.7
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

## Sources

| Accelerator | Numbers | Source |
|---|---|---|
| NVIDIA A100 80GB SXM | 312 TFLOP/s BF16 dense, 2,039 GB/s, 80 GB | [NVIDIA A100 page](https://www.nvidia.com/en-us/data-center/a100/) |
| NVIDIA H100 SXM | 1,979 TFLOP/s BF16 and 3,958 FP8 with sparsity, halved; 3.35 TB/s; 80 GB | [NVIDIA H100 page](https://www.nvidia.com/en-us/data-center/h100/) |
| NVIDIA H200 SXM | Same compute as H100; 4.8 TB/s; 141 GB | [NVIDIA H200 page](https://www.nvidia.com/en-us/data-center/h200/) |
| AMD Instinct MI300X | 1,307.4 TFLOP/s BF16 and 2,614.9 FP8 dense; 5.3 TB/s; 192 GB | [AMD MI300X data sheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf) |

NVIDIA's Hopper datasheets print tensor-core peaks with 2:4 structured sparsity and say in a footnote that dense figures are half. The code stores the printed figure and the dense one in separate fields and only ever computes with the dense one: comparing a sparse peak on one chip with a dense peak on another is an easy way to be off by 2x.

Model shapes come from each model's `config.json`. The parameter count is computed from the shape, not copied, and a test checks it against the checkpoint: 8,030,261,248 for Llama 3.1 8B, 70,553,706,496 for Llama 3.1 70B, 7,241,732,096 for Mistral 7B and 6,738,415,616 for Llama 2 7B.

## What it leaves out

Kernels do not reach peak: well-tuned matmuls get a large fraction of peak FLOP/s, and decode attention gets a fraction of peak bandwidth, and the two fractions differ. Communication between devices under tensor parallelism is ignored. Mixture-of-experts models, where each token uses a subset of the weights, are not modelled. Neither are speculative decoding, prefix caching or the scheduling of prefill and decode on the same device. Each of these changes the answer; the bounds tell you how far from the physical limit a measured number is.

## Development

```
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## License

MIT
