# Llama-3.1-8B prefill layer — solution notes

**Approach.** Keep the baseline's plain-JAX bf16/f32 matmuls (RMSNorm, Q/K/V, RoPE, O-proj,
gated MLP) — XLA already runs those at ~730 TFLOP/s, so I did not touch them. Replace only the
attention with a hand-written Pallas TPU kernel:

* causal flash attention, one program per (q head, q block), kv blocks as the "arbitrary"
  (serial) grid dim so the m/l/acc accumulators stay in VMEM;
* `q`/`k`/`v`/`out` are read as 2-D views `[T, heads*128]` so no transposes or copies are
  needed anywhere (the q/k/v and output layouts match the contract exactly);
* grouped-query heads are handled in the k/v index map (`head // 4`), so no k/v replication;
* exp2 instead of exp, one rescale per kv block, one final `1/l` division;
* blocks fully below the diagonal take a mask-free branch; `p` is rounded to bf16 before the
  value matmul, matching the reference's rounding points.

Block sizes: 512 (tokens>=1024) / 256, `bq == bkc`. Batch>1 or tokens not a multiple of the
block uses the baseline's plain attention path (the 2x19 correctness workload).

**Checked.** Full layer vs the float64 reference on CPU (interpret mode) at 1x256, 1x512,
1x1024 and the 2x19 plain path — all inside tolerance. Kernel-only vs a float64
attention oracle at T = 256/512/1024/2048. `tkb.lower_check` clean on all three workloads;
`scan_solution.py` clean.

**Expected speed.** Fitting the baseline's two times (a·T + b·T²) gives ~1.22 ms of matmul and
~0.43 ms of attention at 2048, and ~4.9 ms matmul / ~6.8 ms attention at 8192. The kernel does
half the attention flops with no score-matrix traffic, so expect ~1.2x at 2048 and ~1.7-2.0x at
8192.
