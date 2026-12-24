# flash_attention_bwd solution

**Approach.** One fused Pallas kernel, one grid step per (batch, head). The whole head's Q/K/V/dO stay in VMEM (≤17 MiB total).
1. Forward recompute: blocked online softmax (256×256 blocks; masked blocks skipped, only diagonal blocks masked) gives the log-sum-exp and delta = rowsum(O·dO), with O in f32. Both are transposed in-kernel into lane-major rows.
2. Backward: key blocks outer, query blocks inner. Works on S^T = K Qᵀ; dK/dV accumulate in loop carries, dQ in an f32 VMEM scratch.
Matmuls take bf16 operands with f32 accumulation; softmax math is f32.

**Checked.** CPU harness passes on the small workloads. lower_check passes for all workloads. A seq-1024 check of the 256-block path had no out-of-tolerance elements (worst error 0.44× allowed). scan_solution reports nothing.

**Expected speed (untested on TPU).** The baseline writes s×s f32 matrices to HBM; this kernel reads the inputs and writes the outputs once, and skips masked blocks. Expected: b1_s4096 ~5–10× faster than 2.74 ms; b4_s1024 and b1_s2048 ~2–3× faster than ~0.32 ms, limited by the MXU and exp work.
