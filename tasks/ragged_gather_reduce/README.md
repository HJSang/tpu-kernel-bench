# Ragged gather-reduce — MoE output combine

## Contract

For every destination token `t` and hidden channel `h`, compute

```text
out[t,h] = sum_r valid_rows_mask[t,r] * topk_weights[t,r]
                    * x[indices[t,r],h]
```

Routes of one token are consecutive. Repeated source indices contribute once
**per route**, not once per distinct index. A false mask entry contributes
exactly zero, and a token with no valid routes has an all-zero output. There
is no normalization by the number or sum of valid routes. Every index,
including an index on a masked route, must be in `[0,num_rows)`; there is no
`-1` sentinel convention.

Inputs are `x:[num_rows,hidden_size]` BF16 and three
`[num_tokens,routes_per_token]` arrays: INT32 indices, BF16 positive routing
weights, and a boolean mask. Output is BF16 `[num_tokens,hidden_size]`.
Baseline and shipped accumulation are FP32; the independent NumPy oracle uses
float64. Inputs are immutable and only the forward pass is in scope.

The upstream API takes flat route arrays. `shipped.py` flattens the last three
inputs and obtains its static `reduce_group_size` from `indices.shape[1]`.
This shape adaptation does not change the operation.

## Kernel path and device requirements

This task requires **TPU v7 or later with SparseCore** (16 SparseCore lanes)
and the pinned Tokamax Mosaic implementation. It is not a CPU or TensorCore
fallback benchmark. The high-level Tokamax API preferentially selects
`mosaic_tpu`, but its wrapper replaces the kernel with XLA when

```text
2 * x.nbytes < 0.6 * pltpu.get_tpu_info().vmem_capacity_bytes
```

(equivalently, `x.nbytes < 0.3 * TensorCore VMEM capacity`). To prevent that
fallback, `shipped.py` directly calls the upstream
`pallas_mosaic_tpu_kernel.ragged_gather_reduce` entry point for every
workload. Thus even the tiny controls must execute the SparseCore kernel.
The timed shapes also follow upstream's large-input regime; its test suite
states that source tensors of at least 64 MiB avoid the wrapper fallback on
the intended device. Confirm the actual VMEM capacity and kernel selection on
the validation machine rather than inferring either from timings alone.

The kernel supports BF16 `x`, a hidden size divisible by the TensorCore lane
count, and at most `2**20` source rows after even-row padding. It internally
pads odd source rows and partial destination blocks and compacts valid routes
with a stable partition. Hidden-size and shape choices here satisfy those
rules on the intended TPU v7 SparseCore configuration.

## Workloads and provenance

| Workload | Tokens | Routes/token | Source rows | Hidden | `x` bytes | Total input bytes | Timed |
|---|---:|---:|---:|---:|---:|---:|---|
| `duplicates_invalid_padding` | 65 | 4 | 271 (257 addressable) | 256 | 138,752 | 140,572 | no |
| `two_route_block` | 64 | 2 | 128 | 512 | 131,072 | 131,968 | no |
| `public_two_route_8192` | 8,192 | 2 | 16,384 | 2,048 | 67,108,864 | 67,223,552 | yes |
| `public_generic_7168` | 2,048 | 8 | 16,384 | 7,168 | 234,881,024 | 234,995,712 | yes |
| `qwen3_5_397b_tp8_prefill_8192` | 8,192 | 10 | 81,920 | 4,096 | 671,088,640 | 671,662,080 | yes |

Total input bytes include `x`, INT32 indices, BF16 weights, and the one-byte
boolean mask; output storage is excluded. The first workload covers duplicate
indices, masked routes, a token with no valid route, odd-row padding,
unreferenced source rows, and a partial 64-token destination block. The
second exercises exactly two adjacent valid routes per token. The generic
workload alternates three valid routes on even tokens with one on odd tokens,
so a 64-token block has 128 valid routes but is not eligible for the fixed-
pair fast path.

The first timed shape and validity pattern come from Tokamax's public tests.
The second combines its public `16384x7168_group8_bf16` argument-spec shape
with the public uneven-pairs test pattern. The last is the pinned
Qwen3.5-397B serving argument spec for per-device MoE combine at ISL 8192,
DP1/TP8 with expert parallelism: top-k 10, hidden 4096, and 81,920 expert-
output rows. **None of the timed workloads is a measured production profile.**
Values, indices, and validity masks are synthetic; upstream's shape
provenance must not be read as production distribution or performance
coverage.

## Correctness and admission status

`reference.py` processes small token blocks to bound float64 gather storage.
`baseline.py` is materialized plain JAX/XLA with FP32 products and reduction.
The `atol=rtol=0.02` every-element bound is wider than upstream's BF16 test
band and was calibrated on TPU v7x (see `task.json` coverage). Hidden controls should include source
row zero and the last addressable row, duplicate-heavy and all-invalid
blocks, different route counts, and distributions with cancellation. CPU
sensitivity tests reject ignored masks, dropped duplicate contributions,
changed valid indices or weights, and mean-versus-sum reduction.
