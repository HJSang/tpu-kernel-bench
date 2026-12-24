# clamped_swiglu_gptoss — solution notes

`/work/solution.py` is a single Pallas/TPU kernel: one program, sequential grid over
32-row tiles.

The baseline runs `jax.nn.sigmoid` on bf16 vectors, which expands to
`neg + exp + f32 divide` (~16 vector ops per element), and reaches only ~450 GB/s.
For 8192 rows the traffic is just 142 MB (0.05 ms at 2.8 TB/s), so the task is
compute bound as compiled, not memory bound.

Kernel design:

* one contiguous HBM→VMEM DMA per tile of 32 full rows (368 KB) — the whole
  interleaved block arrives in registers;
* de-interleave in-register: `reshape (rb, 5760) -> (rb, 2880, 2)`, then take
  `[..., 0]` / `[..., 1]`. A stride-2 slice of the *memref* is illegal in Mosaic
  (`vector.extract_strided_slice` strides are confined, and `bitcast_convert_type`
  is unsupported on the tensor core), so reshape+extract is the way in;
* clamps and the `(up+1)*gate*sigmoid` roundings stay bf16, matching the reference's
  per-step rounding;
* `lax.logistic`, not `jax.nn.sigmoid`: Mosaic lowers it to the single
  `tpu.logistic` instruction. The 1.702 product is bf16, the logistic f32.

Ops per element drop from ~16 to ~8. Checked against the float64 oracle on all
workloads, 4 input sets: max error 0.125, better than the baseline's.
