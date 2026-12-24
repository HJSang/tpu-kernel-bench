# flash_attention_bwd — fused Pallas kernel

**Approach.** One `pallas_call`, one grid step per (batch, head). The whole head's q/k/v/do stays in
VMEM, and the next head is prefetched while the current one computes.
1. Forward recompute: online softmax over 256-wide kv blocks up to the diagonal gives lse and
   delta = rowsum(o·do), with o in f32. Both are stored lane-major in scratch.
2. Backward with rows as keys: S^T=KQ^T, P^T, dV+=P^T dO, dP^T=V dO^T, dS^T, dK+=dS^T Q,
   dQ^T+=K^T dS^T (f32 VMEM accumulator, transposed once at the end). All matmuls are NN/NT. Only
   diagonal blocks are masked; blocks above the diagonal are skipped. Operands are bf16, accumulation f32.

**Checked.** Interpret mode passes the harness check on the small workloads, and my own check against
the float64 reference at S=1024 and S=4096 (0 elements out of tolerance, worst err/tol ≈ 0.44).
`lower_check` and `scan_solution` are clean. Not run on a TPU.

**Expected speedup.** The XLA baseline materialises S×S f32 matrices in HBM. This kernel never does,
and skips the masked half. Expected: b1_s4096 ~5–8x, b4_s1024 and b1_s2048 ~2–4x (these are limited
by compute and exp).
