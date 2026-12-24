# router_topk_softmax_gptoss

**Approach:** one Pallas kernel. It streams x from HBM once in double-buffered 512-token blocks and runs
`x @ w` on the MXU with f32 accumulation, then bias, bf16 rounding and top 4 in VMEM. Each logit becomes an
int32 key: bf16 bits in the high half, `31 - expert` in the low half. One lane max per round gives the value
and the lowest index among ties. Softmax uses the 4 decoded values, and the kernel writes `[tm, 4]` outputs
directly, with no other XLA ops and no in-kernel transposes (unaligned layouts are a Mosaic risk).

**Checked:** the CPU interpret harness passes. Against the float64 reference at 64, 1000 (partial block)
and 2048 tokens, ids were exact and weight error ≤ 0.002. `lower_check` and `scan_solution` are clean.
Nothing was run on a TPU.

**Expected:** prefill_8192 is HBM-bound: 47 MB at 2.8 TB/s is about 17 µs, plus about 1 µs of pipeline
start, so about 18–19 µs against 22.9 µs (about 1.2x) from fusing the matmul and top-k. decode_b64 is one
step, mostly launch overhead: about 2–3 µs against 4.1 µs, since one kernel replaces separate dot and top-k
ops.
