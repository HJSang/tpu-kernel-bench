# mla_decode_absorbed — approach

- XLA does the two per-head projections (q_abs = q_nope @ w_uk, scaled by SCALE and cast to bf16; final
  latent @ w_uv with f32 accumulation). Each reads 16 MiB of weights (~6 us).
- A Pallas flash-decode kernel (grid over batch) does the attention. Cache rows are streamed with manual
  3-deep DMA buffering over a flattened list of only the *valid* 512-row chunks (computed from seq_lens,
  scalar-prefetched), prefetching across batch boundaries. Poisoned slots past seq_len are never read beyond
  the last partial chunk, and that chunk is masked. Online softmax in f32, bf16 probabilities into the PV
  matmul, f32 accumulator in VMEM, normalized latent written as bf16.

Checked: CPU interpret correctness on the harness workload plus a multi-chunk test (5 requests, cap 1536,
mixed lengths) — error vs float64 reference is within ~0.8 of tolerance, smaller than the plain-JAX
baseline's on the same inputs; lower_check for TPU v7x passes on all workloads; scan passes.

Expected: valid rows are ~45-55% of capacity, and the baseline reads the whole cache several times and
materializes logits. b8_c8192: ~44 MB streamed (~16 us) + ~15 us projections -> roughly 3-4x faster.
b64_c4096: ~172 MB (~60 us DMA, likely MXU-bound ~100-170 us) -> roughly 3-4x faster.
