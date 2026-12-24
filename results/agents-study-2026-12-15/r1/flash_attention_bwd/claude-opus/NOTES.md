# flash_attention_bwd solution

**Approach.** One Pallas kernel, one grid step per (batch, head), with the whole head (q, k, v, do) in VMEM.
For each 256-row query block i (128 when seq is not a multiple of 256):
- pass 1 over the key blocks j ≤ i: S^T = K_j Q_iᵀ·scale and dP^T = V_j dO_iᵀ, both kept in f32 VMEM scratch, plus an online m and l and delta = Σ P·dP (equal to rowsum(O·dO), so the forward output is never formed);
- pass 2: P^T = exp(S^T − lse), dS^T = P^T(dP^T − delta), dV_j += P^T dO_i, dK_j += dS^T Q_i, dQ_iᵀ += K_jᵀ dS^T.

Working key-major means the per-query statistics are lane rows and every matmul is NN or NT. That is 5 MXU matmuls per block pair, against 7 for a separate forward plus backward (and the baseline's dense, unfused XLA graph). Only the causal lower triangle is computed. All accumulation is in f32, with bf16 MXU inputs.

**Checked.** CPU interpret mode passes `tiny` and `small_multi_batch`, plus extra tests at S=1024 and S=2048 with 256 blocks (worst element at 0.44 of the tolerance). `lower_check` passes for TPU v7x on all workloads, and the scan is clean. VMEM at S=4096 is about 27 MiB; the limit is set to 56 MiB.

**Expected speedup.** Nothing was measured on a TPU. From MXU/VPU estimates: b4_s1024 about 3–5×, b1_s2048 about 2–4×, b1_s4096 about 8–12× (the baseline materialises S×S matrices in HBM).
