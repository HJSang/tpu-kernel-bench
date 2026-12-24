# dense_decoder_stack_decode: notes

**Approach.** Between two attentions, the work is one contiguous weight stream: `wo` + MLP of layer l,
then Q/K/V of layer l+1 (~120 MB). Each such segment is one Pallas kernel (17 in all). The kernel DMAs 4 MiB
chunks (`[1024, 2048]` bf16; gate/up as strided column blocks) straight from the stacked `[L, ...]` HBM
weights into a 6-slot VMEM ring, keeping 5 chunks in flight. So the stream never drains at the
wo→gate/up→down→qkv boundaries, and no weight slices are copied by XLA. Matmuls run on the MXU (bf16 in, f32
accumulate), and the residual stream and norms are f32. Attention, RoPE and softmax are the baseline's exact XLA code
on the native cache layout.

I first wrote a full single-kernel version (passed on CPU). I dropped it because flattening the cache
`[...,8,64]→[...,512]` is probably a full relayout copy on TPU, given its tiled layout.

**Checked.** CPU interpret: tiny and boundary pass. Real Llama dims at 3, 8 and 16 layers (b8, b1 ctx8192)
stay at ≤0.87 of the tolerance, with nothing outside. `lower_check` gives null errors on all workloads, and `scan_solution` is clean.

**Expected.** The weight-stream share (~1.05 ms of the baseline) could drop by roughly 15–30% if the ring sustains
2.3–2.6 TB/s. Expected speedup is about 1.1–1.25x on all three workloads, smallest on ctx8192, where attention is a bigger share.
None of this was measured on a TPU.
