# qkv_proj_qknorm_rope

**Approach:** one Pallas kernel fuses the matmul, bf16 rounding, per-head RMSNorm and RoPE.
- Grid is (token tiles, 12 column tiles of 512), covering Q, then K, then V. Each weight has its own BlockSpec, and an index map holds an idle weight's block fixed. So each weight block is DMA'd once per token tile, with no concatenation copy.
- Prefill: tm=1024, so the kernel is MXU-bound. Decode: tm=64, one stream over the weights.
- Epilogue on the f32 result in VMEM: bf16 round, lane sum of squares, rsqrt. RoPE uses roll(w·n) = roll(w)·norm(roll(y)), so the roll is f32 and the rest is native bf16 math at the reference's rounding points.
- cos/sin tables come from XLA. The 3D outputs are made by an XLA reshape-copy.

**Checked:** every workload passes the harness in CPU interpret mode (prefill included). A separate decode check had 0 elements out of tolerance. lower_check and scan pass. Not timed (no TPU).

**Expected:** prefill about 0.35–0.45 ms against 0.93 (~2×), since norm and RoPE are fused and about 70 µs of copy remains. Decode about 14–17 µs against 20 µs, close to the 11 µs it takes to stream the weights.
