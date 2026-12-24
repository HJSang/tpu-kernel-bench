# flash_attention_fwd

One Pallas kernel, grid (batch, heads, q_blocks). Each head's whole K and V sit in VMEM, fetched
once per head. A grid step handles bq = min(s, 1024) query rows:
- phase 1: `fori_loop` over fully visible 512-wide kv chunks, no mask;
- phase 2: the diagonal block in 256×256 sub-tiles; tiles above the diagonal are skipped and
  only diagonal sub-tiles are masked.

Online softmax in f32 with exp2 (q pre-scaled by log2(e)/sqrt(d)). Matmuls are bf16 with f32
accumulation, as in the baseline.

Checked: CPU interpret check passes (tiny, small_multi_batch). A custom test at s=1536 and 2048
covers phase 1. Worst error is about 0.3× tolerance, the same as the baseline. `lower_check` and
`scan_solution` are clean. Not run on a TPU.

Expected: the baseline computes the full s² logits through HBM. This kernel does about half the
work (causal skipping) and stays in VMEM. Rough guesses: b4_s1024 and b1_s2048 about 3× (limited
by exp/MXU throughput and grid-step overhead), b1_s4096 and b1_s8192 about 10×.
