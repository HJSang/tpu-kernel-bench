# llama31_8b_layer_prefill — notes

**Approach.** Plain JAX/XLA, the baseline's operations and bf16 rounding points, but attention is only
computed on the causal triangle. Queries are cut into blocks of 1024 tokens; block `[start, stop)` is
scored against keys `[0, stop)` only (later keys are masked for every query of the block, so they
contribute exactly zero). Score/softmax/value work drops to (n+1)/(2n) of the square: 75% at 2048
tokens (2 blocks), 56% at 8192 (8 blocks). Projections, RoPE, RMSNorm and the MLP are the baseline's.
No Pallas: nothing here could be timed, so I kept to a change whose saving is structural.

**Checked (CPU only).**
- Harness `odd_tokens`: passes.
- Blocked path at 37 tokens with blocks 5/8/16/37/64: passes the reference, bit-identical to the baseline.
- Attention stage alone at 2048 tokens, block 1024 vs unblocked: bit-identical.
- `lower_check`: all three workloads lower for TPU v7x. `scan_solution`: clean.
- Not run: the full timed shapes, and nothing on a TPU.

**Expected speedup (estimates, not measurements).** Fitting the two baseline times to `a·T + b·T²`
puts the quadratic (attention) part at about 0.43 of 1.65 ms and 6.8 of 11.7 ms.
- 8192: about 11.7 → 8.7 ms, roughly 1.3x.
- 2048: about 1.65 → 1.54 ms, roughly 1.05–1.07x; this one is close to the noise threshold, and the
  extra per-block ops could eat part of it.
