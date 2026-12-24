Two Pallas sweeps implement the FP32 token recurrence and its analytic VJP.
A 128-lane row packs all heads, with 16 value channels per head on
public_training_smoke. Each sweep streams 16-token blocks and keeps the
segment states in VMEM. The reverse sweep rebuilds the updated state from
the saved decayed state and residual. XLA handles normalization, gate
activation and the remaining gradient reductions.

Both untimed cases passed the CPU harness on all four input sets. Repeating
the non_tile_varlen heads to exercise four value tiles also passed. The
source scan and TPU7x lowering passed for the submission. I estimate under
14 MiB of double-buffered blocks for the larger sweep, allowing for sublane
padding.

I expect roughly 2–4× over 2.99 ms on public_training_smoke. The sweeps
replace chunk matrix construction and differentiation with vector operations
on 16.8 million state elements per pass. The main costs are serial reductions,
packing and streaming the 64 MiB history. No TPU was available to measure
timings or check final compilation.
