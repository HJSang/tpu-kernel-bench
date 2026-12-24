# attention_prefill_gqa — notes

**Approach (plain JAX/XLA, no Pallas).** The baseline scores all T×T pairs and masks half. I cut the
token axis into query chunks of 512 rows (≤16 chunks); chunk `[s, e)` only uses keys `[0, e)`, so
both matmuls and the softmax touch (n+1)/(2n) of the elements: 62.5% at 2048 (n=4), 53% at 8192
(n=16). Query heads sharing a KV head are stacked into one matmul, and all (batch, KV head) pairs
go through one batched op per chunk, replacing the 32-iteration `lax.map`. Rounding points are the contract's.

**Checked (CPU only; nothing ran on a TPU).**
- Harness `odd_gqa`: pass. `lower_check`: all four workloads `null`. `scan_solution`: clean.
- Against the float64 reference at the real llama-2048 and qwen-b4-2048 shapes, plus small shapes
  with forced multi-chunk splits: pass, worst error 0.58× tolerance, output bit-identical to the
  baseline on CPU.
- llama-8192 shape against the reference (one input set): pass, worst error 0.40× tolerance.

**Expected speedup (estimate, unmeasured).** Fitting the three baseline times to
per-element + per-row + per-loop-iteration costs gives roughly 1.8× (llama 2048), 1.5× (llama
8192), 1.4× (qwen). Risk: XLA on TPU may treat the larger batched ops differently from the
per-head loop.
