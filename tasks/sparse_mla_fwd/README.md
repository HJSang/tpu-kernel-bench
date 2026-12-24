# SparseMLA forward (draft)

Single-device sparse multi-head latent attention over a paged, compressed KV
cache. This is the attention consumer that can later be composed with
`lightning_indexer_fwd`; this standalone draft receives `topk_indices` rather
than running the indexer inside its timed region.

## Contract

For each query token and head, valid top-k entries identify **logical token
positions within that token's sequence**. `-1` entries contribute nothing.
The page table maps logical pages to physical pages. With `p = exp(logit - m)`
and `m = max(swa_m, max_k(logit))`, the output merges sparse attention with the
previous sliding-window state and attention sinks:

```
l = swa_l * exp(swa_m - m) + sum_k(p) + exp(attention_sink - m)
out = (swa_accumulation * exp(swa_m - m) + sum_k(p * kv)) / l
```

The softmax scale is fixed to 1.0. Output is BF16
`[num_tokens,num_heads,512]`; only the forward pass is in scope.

The cache layout is the DeepSeek-V4 compressed sparse-attention layout used by
Tokamax, not an ordinary BF16 page tensor:

- `cache_kv_nope`: INT32 `[num_pages,page_size,128]`, packing 448 FP8 E4M3
  NoPE values and 64 lane-periodic E8M0 scales per token.
- `cache_kv_rope`: INT32 `[num_pages,page_size/4,128]`, packing 64 BF16 RoPE
  values per token, four tokens per row.
- `q` and `swa_accumulation` are BF16. Top-k is a positive multiple of 128.
  Inputs are immutable and there is no cache-write or backward contract.

`inputs.py` independently packs the cache and randomizes physical page tables.
`reference.py` independently unpacks it and evaluates the operation in float64;
it does not import Tokamax. `baseline.py` is materialized plain XLA and
`shipped.py` calls `PallasTpuSparseMla` from Tokamax 0.0.18 at commit
`9f1e8fb69d5d59a2235e7c80e01e1db34cb26928`.

## Workload and admission status

The tiny cases cover partial retrieval (so changing top-k can matter), `-1`
top-k padding, a numerically active SWA/sink merge, mixed query lengths, and
partially occupied pages. The timed cases extend
Tokamax's public generation patterns to 512-entry retrieval with 64-head
decode and 32-head mixed prefill/decode. **They are not production profiles.**

The initial public calibration covers both implementations, five workloads,
and four input sets each (40 records, including fully padded retrieval). The
maximum absolute error was `0.00362347`; the contract now uses `atol=0.005`,
`rtol=0.01`, with no outlier fraction. This is calibrated only for these public
smoke distributions. Hidden controls should extend the public empty-retrieval,
page-table, selected-token, and SWA/sink checks, and cover malformed padding
rejection and non-unit softmax scale as a separate variant if justified by a
call site.

## Public-smoke validation

Under JAX 0.12.1 / Tokamax 0.0.18 on TPU v7x, both implementations pass all
five workloads. Two fresh processes per implementation and 30 timed calls per
timed workload give:

| Workload | Materialized-XLA floor (ms) | Shipped Pallas (ms) | Speedup |
|---|---:|---:|---:|
| `decode_h64_topk512` | 0.315911 | 0.223162 | 1.416x |
| `mixed_h32_topk512` | 0.700909 | 0.281692 | 2.488x |

The all-baseline fresh-process noise threshold is 14.10%, so the shipped
implementation reaches **standalone R3** on these public patterns. Raw results
are in `results/sparse_mla_fwd/20261120-214340/` (removed in repo cleanup); calibration and logs are in
`results/validation-sparse-mla-2026-11-20/` (removed in repo cleanup).

This is standalone headroom against the current materialized-XLA baseline,
**not production or composed headroom**. Production-default enablement,
production shapes/distributions, independently optimized controls, compile
accounting, and unchanged composed indexer-to-attention timing remain open.
That composed check must preserve both call boundaries and verify that changed
selected positions change downstream attention.
