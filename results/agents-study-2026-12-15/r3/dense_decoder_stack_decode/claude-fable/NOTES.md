# dense_decoder_stack_decode: notes

**Approach.** Pure XLA, no Pallas (nothing here could be timed or compiled by the TPU compiler).
The weight stream is the baseline's, unchanged. Only attention changes, and only in the shape bucket
`batch == 1 and capacity >= 4096` (the ctx8192 workload). The baseline concatenates the new token onto
the cache and uses the KV head as a dot batch dimension, which I believe forces a transposed, materialised
copy of K and V per layer. My path reshapes K/V to `[C, 512]` and uses canonical matmuls:
`K @ Qblock` (block-diagonal queries, zeros elsewhere) and `P^T @ V`, taking the per-head diagonal blocks;
the new token's score/value are added separately. Rounding points are the contract's.

**Checked (CPU only).** Harness untimed workloads pass; `lower_check` clean on all five; scan clean.
The dense path alone matches the reference on tiny/boundary plus batch-1, empty, full and 4096-capacity
cases, and on ctx8192 at full size (two seeds): worst error 0.56–0.67 of the bound, baseline 0.66–0.74.

**Expected speed (not measured).**
- `llama1b_b1_ctx2048`, `llama1b_b8_ctx2048`: same program as the baseline, 1.00x.
- `llama1b_b1_ctx8192`: about 1.04–1.08x. Baseline timings imply cache bytes cost ~1.6x weight bytes;
  removing the copy should save ~0.05–0.1 ms of 1.295 ms. If XLA makes no such copy, expect parity.
