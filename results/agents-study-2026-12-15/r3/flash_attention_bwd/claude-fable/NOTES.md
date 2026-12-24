# flash_attention_bwd: notes

**Approach.** Plain JAX (XLA), no Pallas. Closed-form VJP instead of `jax.vjp`, blocked over query
rows: the queries are cut into 4 row chunks, and chunk *i* only touches the key prefix it can see
causally. That drops all seq x seq work (matmuls, softmax, cotangent products) to 10/16 of the dense
square. Per chunk: every matmul has bf16 operands with f32 accumulation (the baseline's lowered
backward has four dots with an f32 operand), and the softmax-normalisation term comes from
`sum(o * do)` rather than a second seq x seq reduction. Logits, softmax, `ds` and the gradient sums
stay in f32.

**Checked (CPU only, no TPU here).** Harness correctness passes on all five workloads, including the
three timed ones (seed 0, four input sets each). `lower_check` is clean on every shape;
`scan_solution` is clean. Error margins match the baseline's (worst element about 0.4x the tolerance
at seq 1024).

**Expected speedup: not measured.** Estimates from work counts only:
- b4_s1024, b1_s2048: roughly 1.3-2x (0.625x elements, cheaper matmuls, fewer passes; about 4x
  more XLA ops, whose overhead I could not measure).
- b1_s4096: 1.6x or more; possibly ~3x if the baseline's superlinear cost there comes from array
  size, since every chunk is no larger than the s2048 workload's arrays.
