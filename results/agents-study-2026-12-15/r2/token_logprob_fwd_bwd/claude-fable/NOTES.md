# token_logprob_fwd_bwd — notes

**Approach.** For `M % 8 == 0`, `V % 128 == 0` (all timed workloads): one Pallas kernel, grid over
8-row slabs. Each `(8, V)` logits slab is DMA'd into VMEM once and its gradient slab written once
(2 HBM passes; the baseline needs max, sum-exp, scatter and VJP passes). In VMEM, three unrolled
sweeps over `(8, 128)` tiles: (A) row max + target logit, (B) `exp(x - max)` into the output
slab + row sum, (C) in-place scale by `-g/sum`, adding `g` at the target. Other shapes (the
two correctness workloads) use a fused plain-XLA formula.

**VMEM.** Four slabs (double-buffered in/out): 18.6 MiB at V=151936, 30.3 MiB at V=248320;
`vmem_limit_bytes` is 48 MiB.

**Checked (CPU only).** Harness correctness on all five workloads (timed ones in interpret
mode); extra interpret tests (saturated logits, edge targets); worst error ~0.02x of the bound;
`lower_check` and `scan_solution` clean.

**Not checked.** Nothing ran on a TPU: Mosaic compile, VMEM fit and speed are unverified.

**Expected speedup** (estimate, not measured): 1.5–3x on all three timed workloads, from one HBM
read + one write and one `exp` per element; the low end if compute-bound rather than DMA-bound.
