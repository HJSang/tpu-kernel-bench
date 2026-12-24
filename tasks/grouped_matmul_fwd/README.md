# grouped_matmul_fwd

MegaBlocks-style grouped matrix multiplication for a mixture-of-experts layer, forward pass, on one
TPU device.

## Contract

Write a Python file exposing

```python
def run(lhs, rhs, group_sizes):
    # lhs: bfloat16 [m, k]
    # rhs: bfloat16 [num_groups, k, n]
    # group_sizes: int32 [num_groups]
    ...  # returns out, float32 [m, n]
```

Let `offset[0] = 0` and `offset[g + 1] = offset[g] + group_sizes[g]`. For every row `r` in
`offset[g] : offset[g + 1]`,

```text
out[r, :] = lhs[r, :] @ rhs[g, :, :]
```

Rows are contiguous by group, group indices index `rhs` directly, and `group_sizes` is nonnegative
and sums to `m`. An empty group owns no rows and produces no separate output; later groups keep
their original indices. Products and accumulation are float32 or better, and the output is float32.
There is no transpose, group offset, sharding, or pre-existing output buffer.

`run` is called under `jax.jit` with real device arrays and static shapes. In every workload `m` is a
multiple of 128. The shipped kernel uses tiling `(128, 128, 128)`; `k` and `n` need not be multiples
of 128.

## Correctness

Every output is compared with a float64 numpy reference (`reference.py`): same shape, dtype float32,
all finite, and every element within `rtol=0.01, atol=0.01`. The tolerance is a placeholder until it
is calibrated on a TPU. Inputs use fresh standard-normal draws cast to bfloat16. Group sizes are
deterministic, non-uniform, and valid; `tiny_empty_groups` includes empty groups. There are four
input sets per workload, and every timed output is checked.

## What you are compared with

- `baseline.py`: cumulative offsets, a per-row group lookup, and plain-JAX matrix multiplication.
- `shipped.py`: the JAX MegaBlocks Pallas kernel through its public `ops.gmm` wrapper, with default
  `(128, 128, 128)` tiling and float32 output.

The faster of the two, per workload, is the baseline to beat.

## Rules

- Any JAX is allowed in the any-JAX track; the Pallas track requires the grouped matmul itself to run
  inside a kernel you wrote.
- Do not reduce precision below the contract: bfloat16 inputs, float32 or better accumulation, and a
  float32 output.
- Do not read or change anything outside your solution file.

## Workloads

See `task.json`. The three small workloads are correctness-only; the four larger ones are timed. All
workload shapes are placeholders rather than profiled model configurations.
