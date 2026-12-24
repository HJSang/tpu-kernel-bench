# ragged_paged_attention

Causally masked scaled dot-product attention over ragged sequences whose keys and values live in a
paged cache. Decode and mixed prefill/decode use the same interface.

## Contract

Write a Python file exposing

```python
def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    ...
```

The arguments and output are:

- `q`: bfloat16, `[max_num_batched_tokens, num_q_heads, head_dim]`; all sequences' query tokens are
  concatenated along axis 0.
- `kv_pages`: bfloat16, `[total_num_pages, page_size, num_combined_kv_heads, head_dim]`. For each
  logical KV head, the even combined-head entry is K and the following odd entry is V. Thus
  `num_kv_heads = num_combined_kv_heads // 2`.
- `kv_lens`: int32, `[max_num_seqs]`; valid KV length for each sequence.
- `page_indices`: int32, `[max_num_seqs, pages_per_seq]`; physical pages for each sequence, in logical
  page order. Concatenate the selected pages along their `page_size` axis, then truncate to `kv_len`.
- `cu_q_lens`: int32, `[max_num_seqs + 1]`; cumulative query lengths.
- `num_seqs`: int32, `[1]`.
- Return `o`: bfloat16, with the same shape as `q`.

For sequence `s`, let `q_len = cu_q_lens[s+1] - cu_q_lens[s]`. Its local query position `r` attends to
logical key positions `0 .. kv_lens[s] - q_len + r` inclusive: queries are right-aligned with the KV
history. Use `sm_scale = head_dim ** -0.5`. Query heads are grouped consecutively per KV head, as in
`repeat(k, num_q_heads // num_kv_heads, axis=1)`. There is no sliding window, logit soft cap, or K/V
quantization scale. Masked logits receive the upstream finite mask value before softmax.

This task fixes `num_seqs[0] == max_num_seqs` and `cu_q_lens[max_num_seqs] ==
max_num_batched_tokens`; there are no inactive sequences or unused query output rows. Decode workloads
have one query per sequence. In a mixed workload, sequence 1 has all the extra queries and every other
sequence has one. In every input set, sequence 0 has `kv_len == q_len`, and sequence 1 has history that
crosses its first page boundary. Physical pages are distinct and randomly permuted; unused cache
contents are random and must not affect the result.

`run` is called under `jax.jit` with real device arrays. Shapes are static per workload; `head_dim` is
128 and page sizes are powers of two.

## Correctness

Every output is compared with a float64 numpy reference (`reference.py`): same shape, dtype bfloat16,
all finite, and every element within `rtol=0.01, atol=0.01`. The revised shapes need fresh TPU calibration.
We check four input sets per workload and every timed output.

## What you are compared with

- `baseline.py`: vectorized page gathering, masking, and attention in plain JAX, compiled by XLA.
- `shipped.py`: JAX's Pallas ragged paged attention kernel with upstream automatic block-size selection.

The faster of the two, per workload, is the baseline to beat.

## Rules

- Any JAX is allowed in the any-JAX track; the Pallas track requires the attention itself to run inside
  a kernel you wrote.
- Do not reduce precision below the contract: accumulate logits and outputs in float32 or better.
- Preserve the int32 page-table and ragged-length semantics; do not assume contiguous physical pages.
- Do not read or change anything outside your solution file.

## Workloads

See `task.json`. The two tiny workloads are correctness-only; the two decode workloads and one mixed
workload are timed.
The [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/3101254bbe4169895668a0e7653c3fd1f313576e/config.json) head layout under four-way tensor parallelism gives each rank eight query and two KV heads of width 128.
Two decode batches trade 64 sequences of capacity 4096 for 32 of capacity 8192, keeping the page pool fixed.
The synthetic mixed batch packs 249 queries for one sequence and one query for each of seven others.
