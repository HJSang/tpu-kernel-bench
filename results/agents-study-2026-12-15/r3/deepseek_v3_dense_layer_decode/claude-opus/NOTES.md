# deepseek_v3_dense_layer_decode

**Approach.** The projections, RoPE, `wo` and the MLP are the same XLA code as the baseline. Attention is a Pallas kernel that keeps the unabsorbed, per-head math the contract asks for. Its grid is (head group of 32, batch, 512-position KV block). The `w_kvb^T` slice for a head group stays in VMEM. Cache block indices are clamped using `seq_lens` (scalar prefetch), and blocks past `seq_len` are not computed at all. The baseline expands K/V for all 4097 positions; this kernel does only the valid ones (about 45% at b8, about 40% at b32). For each head, `kv^T = W_h^T @ c^T` runs on the MXU and is rounded to bf16. Scores and PV use a lane-dense, transposed layout with online softmax. The new token's score and V are computed outside the kernel and merged at the end.

**Checks.** The CPU check (capacity 64) passes. A custom batch-3, capacity-1024 multi-block test with partial and full blocks passes, with max err/tol 0.48 (the baseline gets 0.68). The TPU v7x lowering check passes on all workloads. The scan is clean. Nothing was run on a TPU.

**Expected speedups.** These are estimates, not measurements. The kernel needs about 6 µs per computed block step (VPU-bound), plus about 0.5 ms of weight streaming. b8: about 1.3 ms against 5.17 ms (about 3–4×). b32: about 3–3.5 ms against 18.3 ms (about 5×).
