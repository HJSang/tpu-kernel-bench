# flash_attention_fwd

Causal scaled dot-product attention, forward pass, on one TPU device.

## Contract

Write a Python file exposing

```python
def run(q, k, v):  # each bfloat16, shape [batch, heads, seq, head_dim]
    ...            # returns o, bfloat16, shape [batch, heads, seq, head_dim]
```

- `o[b, h] = softmax(q[b, h] @ k[b, h].T / sqrt(head_dim) + causal_mask) @ v[b, h]`
- Causal mask: query position `i` sees key positions `0..i` only.
- `run` is called under `jax.jit` with real device arrays; shapes are static per workload.
- `head_dim` is 128 in every workload; `seq` is a multiple of 128.

## Correctness

Every output is compared with a float64 numpy reference (`reference.py`): same shape, dtype bfloat16,
all finite, and every element within `rtol=0.01, atol=0.01`. These revised shapes require fresh TPU calibration.
We check four standard-normal input sets per workload and every timed output.

## What you are compared with

- `baseline.py`: the same math in plain JAX, compiled by XLA.
- `shipped.py`: the Pallas flash attention that ships with JAX, at default block sizes.

The faster of the two, per workload, is the baseline to beat.

## Rules

- Any JAX is allowed in the any-JAX track; the Pallas track requires the attention itself to run
  inside a kernel you wrote.
- Do not reduce precision below the contract: accumulate logits and outputs in float32 or better.
- Do not read or change anything outside your solution file.

## Workloads

See `task.json`. The two small workloads are correctness-only; the four larger ones are timed.

The timed shapes use [Llama-2-7B](https://huggingface.co/NousResearch/Llama-2-7b-hf/blob/8efe6c9b93655b934e27bd9981e3ec13e55aee9d/config.json) multi-head attention.
Its 32 query and 32 KV heads each have width 4096/32 = 128. We use 16 heads per rank under two-way tensor parallelism and also test all 32 heads.
Synthetic batches hold 4096 tokens in total and vary sequence length to change the amount of attention work.
