# flash_attention_bwd

Backward pass (vector-Jacobian product) of causal scaled dot-product attention on one TPU device.

## Contract

Write a Python file exposing

```python
def run(q, k, v, do):  # each bfloat16, shape [batch, heads, seq, head_dim]
    ...                # returns (dq, dk, dv), each bfloat16 with its primal's shape
```

- The primal is `o[b, h] = softmax(q[b, h] @ k[b, h].T / sqrt(head_dim) + causal_mask) @ v[b, h]`.
- Causal mask: query position `i` sees key positions `0..i` only.
- `do` is the cotangent of `o`. The outputs are the VJP of `sum(o * do)` with respect to `q`, `k`,
  and `v`, in that order. There is no attention bias or segment mask.
- `run` is called under `jax.jit` with real device arrays; shapes are static per workload.
- `head_dim` is 128 in every workload; `seq` is a multiple of 128.

## Correctness

Every output is compared with a float64 NumPy reference (`reference.py`): same shape, dtype bfloat16,
all finite, and at least 99.99% of the elements of each output within `rtol=0.01, atol=0.01`; no
element may miss by more than 10 times that. Calibrated on a v7x TPU on 2026-11-20 (see `task.json`). Inputs are fresh standard-normal draws; four
different input sets per workload, and every timed output is checked.

## What you are compared with

- `baseline.py`: `jax.vjp` of the template task's plain-JAX forward math, compiled by XLA.
- `shipped.py`: `jax.vjp` of the Pallas flash attention that ships with JAX, at default block sizes.

The faster of the two, per workload, is the baseline to beat.

## Rules

- Any JAX is allowed in the any-JAX track; the Pallas track requires the backward attention itself to
  run inside a kernel you wrote.
- Do not reduce precision below the contract: accumulate attention logits, probability/cotangent
  products, and gradients in float32 or better.
- Do not read or change anything outside your solution file.

## Workloads

See `task.json`. The two small workloads are correctness-only; the three larger ones are timed.
