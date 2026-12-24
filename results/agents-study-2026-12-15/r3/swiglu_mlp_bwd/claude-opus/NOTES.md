# swiglu_mlp_bwd — approach

Two Pallas kernels (x.T is materialized by XLA, ~15/60 µs):

1. **Fused recompute + weight grads**, grid (I/256 outer, T/512 inner). The w_gate/w_up/w_down
   column tiles stay resident in VMEM while token tiles of x, x.T and dy stream through. Each step
   recomputes g, u (bf16-rounded), dh on the MXU (K=2560), does the SwiGLU backward in f32 in VMEM,
   writes dg/du once in bf16, and accumulates dw_gate, dw_up (x.T@dg, NN) and dw_down (h.T@dy, one
   f32 tile transpose) in resident f32 output blocks. No g/u/a/h/dh round trips to HBM.
2. **dx** = dg@w_gate.T + du@w_up.T: (1024×2560) f32 accumulator, K streamed in 512 tiles (NT dots).

Precision is the baseline's (bf16 MXU operands, f32 accumulation, same rounding points).

Checked: CPU interpret correctness on odd_tokens (257, padded to 512), TPU v7x lowering on all
workloads, scan clean. VMEM ~45 MB (limit raised to 60 MB). Not timed on a TPU.

Expected: kernel 1 arithmetic intensity ~512 flop/B, kernel 2 ~730, so both should be MXU-bound;
total 8 matmuls ≈ 1.63 / 6.5 TFLOP. At ~85% of MXU peak that is ~1.7 ms / ~6.7 ms vs 2.135 / 9.118
ms baseline, i.e. roughly 1.2–1.35x on both timed workloads.
