# lm_head_argmax — notes

**Approach.** Batch 1 keeps the XLA path (a matvec whose logits are tiny, already at the HBM roofline).
For batch > 1, a Pallas kernel streams `lm_head` from HBM in [hidden, 1024] column chunks through a
ring of 4 VMEM buffers (manual async copies; 3 DMAs always in flight). Each chunk goes through the MXU and is folded into per-lane running
(max, lowest index) accumulators. A final cross-lane
reduce picks the lowest id among equal maxima. The ragged vocab tail (151936 % 1024 = 384,
128256 % 1024 = 256) gets one static DMA of its own. The f32 logits (about 39 MB / 33 MB at b64) are
never written to or read back from HBM.

**Checked.** All workloads pass the full CPU harness check (interpret mode, including the full-size
ones). Exact ties go to the lowest id. TPU v7x lowering passes
for every workload. VMEM use is at most about 36 MB, with the limit set explicitly.

**Expected.** b64 workloads: about 5–8% faster (0.271→~0.25 ms, 0.343→~0.325 ms), because the logits
round trip is removed and the weight stream runs at the roofline. b1: same as the baseline (same XLA code).
