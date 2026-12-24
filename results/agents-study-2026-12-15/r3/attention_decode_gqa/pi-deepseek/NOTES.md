# attention_decode_gqa — approach

`/work/solution.py` has one Pallas TPU kernel, used for the two Llama shapes, plus a
dense masked-JAX fallback for anything else (the `odd_cache` workload: capacity 37).

Pallas kernel: grid `(batch, kv_heads)`, so one program owns one request's cache slice
for one KV head. The cache `[B, cap, KV, 128]` is viewed as `[B, cap, KV*128]` (free
reshape) so the KV-head block is a 128-wide block index; each program DMAs the whole
prefix of K and V once (`[cap,128]` bf16 = 2 MB at cap 8192), forms the
`q_heads/kv_heads = 4` bf16 score rows (padded to a full 8-row MXU block), masks every
slot at or past `seq_lens[b]` with -1e30 before the max, so the POISON tail can never
enter the softmax, then does one exact softmax (single block, no online rescaling) and
`p_bf16 @ v` with float32 accumulation. Queries and outputs are padded to 8 rows; the
padding rows are dropped by a tiny slice in JAX.

Why it should be fast: the baseline serialises 256 (b8) / 2048 (b64) tiny `lax.map`
dots; this reads each K/V byte of the cache exactly once, in two big DMA chains per
program, with only 64 (b8) / 512 (b64) programs. Estimated ~0.3 ms vs 2.86 ms and
~1.8 ms vs 17.9 ms (≈9x on both), bounded by DMA latency per program.

Checked: solution scan, TPU v7x lowering at all three workloads, CPU interpret-mode
correctness vs `reference.py` at G=1/2/4/8, capacities 128-8192, uneven lengths
including 1, and the harness `--untimed-only` run (error null).
