# linear_bf16 solution

**Approach.** Roofline check: the three prefill GEMMs already run at about 890–910 TFLOP/s in XLA (~78% of
one v7x TensorCore's bf16 peak), and the LM head already streams its 778 MB of weights at about 3.2 TB/s.
I didn't expect a hand-written kernel to beat those reliably, so they keep the exact baseline path
(`jnp.dot`, f32 accumulation, cast to bf16), and should time the same as the baseline.

The Llama o_proj decode (64x4096 @ 4096x4096) is weight-bound, 32 MiB, but XLA only reaches about
2.2 TB/s. It goes to a Pallas kernel that runs over K, 16 steps. Each step reads one contiguous
256x4096 row slab of w (2 MiB, double-buffered), multiplies, and adds into a resident f32
(64,4096) accumulator. It writes bf16 on the last step. Small blocks keep the startup load at about
0.7 µs. About 6 MiB of VMEM.

**Checked.** CPU harness passes (odd_projection), lowering for TPU7x passes on every workload, and the
scan is clean. In interpret mode the kernel's output at the o_proj shape matches float64 (max
normalized error 0.19 of the tolerance).

**Expected.** o_proj: ~15.4 µs → ~11.5–12.5 µs (~1.25x), if DMA reaches ~3 TB/s. All others: 1.0x
(same XLA program).
