# attention_prefill_gqa — Pallas TPU flash attention

**Approach.** One Pallas program per (128-token query block, kv head, batch).
All query heads sharing a kv head are stacked along the row axis of one tile
(`M = 128*group`), so each K/V block is DMA'd once per group instead of once per
head and both matmuls run with `M` rows. The KV loop is an `emit_pipeline`
(double-buffered async DMA) over blocks `0..i`; block and kv-block sizes are
equal, so the causal mask is only needed on the last (diagonal) block: a
precomputed `(M,128)` add-bias gated by one scalar fma. Softmax is the online flash form in fp32 (base-2 exponentials); precision
follows the oracle exactly: bf16 scores, bf16 `128**-0.5` scaling,
`finfo(bf16).min` masking, fp32 softmax, bf16 `p`, fp32 `p@v`.

**Layout.** `q`/`out` viewed as `[B,T/128,128,H*D]`, `k`/`v` as `[B,T,Hkv*D]`
(free reshapes) to satisfy Pallas' (8,128) block rules with head_dim minor.

**Checks.** `scan_solution.py` clean; `lower_check` error-free on all four
workloads; interpret mode matches the baseline with 0% of elements outside
`rtol=atol=0.02` (max diff 0.0176) for every workload shape (group 2/4/8, batch
1/4); CPU harness passes `odd_gqa` (odd token counts use a plain-JAX fallback).

**Expected.** ~5x llama-2048 (0.84→~0.17 ms), ~5x llama-8192 (7.37→~1.3 ms),
~6x qwen3-2048 (2.57→~0.45 ms).
