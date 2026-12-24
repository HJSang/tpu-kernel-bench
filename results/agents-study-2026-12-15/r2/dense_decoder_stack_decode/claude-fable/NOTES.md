# dense_decoder_stack_decode: notes

**Approach.** Pure XLA (no Pallas), layer loop unrolled as in the baseline; the seven weight matmuls
per layer are byte-for-byte the baseline's HLO. Only attention changed, so the KV cache is read once,
in its stored layout:

- cache `[C, kv_heads, head_dim]` is reshaped (free) to `[C, kv_dim]`;
- scores = `K (C x 512) @ Qbd (512 x 32)`, a block-diagonal query matrix (off-blocks are exact zeros);
- out = `P^T (32 x C) @ V (C x 512)`, keeping the diagonal blocks;
- the new token is not concatenated: its score/value enter the softmax analytically.

The baseline concatenates `[B, 2049, 8, 64]` copies of K and V per layer and runs dot_generals with
batch dims `[0,1]x[0,2]` (non-canonical, needs a transposed copy).

**Checked (CPU only, no TPU here).** Harness small workloads pass; `lower_check` clean on all five
shapes; `scan_solution` clean; all three full Llama-1B shapes vs the float64 reference with one input
set each: every element inside the bound, worst 0.64-0.90 of it (baseline on the same inputs: 0.65-0.84).

**Expected speed (estimates, unmeasured).** Baseline handles cache bytes at ~1.1 TB/s vs ~1.85 TB/s
for weights. If the cache reaches the weight rate: b8 ~1.10-1.15x, b1 ctx8192 ~1.05-1.08x,
b1 ctx2048 ~1.00-1.02x (attention is only ~5% there). Weight streaming is unchanged, so no
regression is expected, but none of this was timed on a TPU.
