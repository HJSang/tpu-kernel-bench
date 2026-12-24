# linear_bf16 — notes

**Approach.** `solution.py` keeps the XLA MXU path (the baseline expression) on every workload.
I found no path I could justify as faster, so I did not ship an untestable Pallas kernel.

**Why.** The baseline's five device times fit one model (inferred, not measured by me):

`t ≈ 6.7 us + 0.907 ns × (32 × RHS tile loads + LHS vregs)`

- 0.907 ns is the nominal bf16 MXU rate in JAX's `tpu_info` for TPU7x (1.155e15 ops/s per core).
- A 256×256 weight tile is re-staged for each 1024-row accumulator block (128 accumulators of (8, 256) per MXU).
- Fit against the table: W1 and W4 exact (they set the two constants), W2 +4%, W3 −1.5%, W5 −8%.

So XLA is on the MXU port bound for the prefill shapes and on the weight-streaming/HBM bound for the decode shapes.
A Pallas `jnp.dot` kernel has the same accumulator limit and adds per-step DMA sync.
The low-level MXU primitives have no interpret-mode support, so they could not be checked here.
Fewer MACs (Strassen) or fp8 would break the precision contract.

**Checked.** CPU correctness (`odd_projection`: pass), TPU7x lowering for all six workloads (all `null`), `scan_solution.py` (clean). Nothing was run on a TPU.

**Expected speedup.** 1.00× on all five timed workloads (same program as the baseline): R2 expected, not R3.
