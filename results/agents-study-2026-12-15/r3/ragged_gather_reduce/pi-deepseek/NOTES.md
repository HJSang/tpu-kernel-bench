# ragged_gather_reduce — solution notes

## Approach
`/work/solution.py` is plain JAX/XLA, no Pallas. On TPU a gather cannot be fused
into its consumer (and Pallas TensorCore cannot issue an indirect HBM DMA in this
JAX — only SparseCore can, which is what `shipped.py` uses), so the floor for an
XLA solution is one bf16 write + one bf16 read of the gathered rows. The baseline
materialises `x[indices]` and then converts/multiplies/selects it in float32,
streaming extra copies of the `[T,R,H]` block. Instead:

* the mask is folded into the route weight as `w = weights.f32 * mask.f32`
  (exact, 0/1), so the hot loop has no per-element `select`;
* each route is gathered on its own as `[T,H]` bf16 with
  `lax.gather(..., mode=PROMISE_IN_BOUNDS)`, converted to f32 and FMA-ed into the
  accumulator in a Python loop — the whole tail is elementwise, so XLA always
  fuses it into one kernel and no float32 `[T,R,H]` intermediate ever exists.
  Accumulation stays FP32 (same numerics as the baseline, not bf16).

## Checked
* CPU harness, all 5 workloads (`error: null`), plus `--untimed-only`.
* `tkb.lower_check` for TPU7x: all 5 workloads lower (`null`).
* `validation/scan_solution.py`: clean.
* Examined Pallas internals: TC `dma_start` has no indexed-source lowering and
  `lax.gather` in a TC kernel requires the source in VMEM, so a fused
  gather+reduce kernel is not expressible; hence XLA.

## Expected speed
Traffic per call = `2*T*R*H*2 + T*H*2` bytes vs roughly 4-5x that for the
baseline graph: ~1.5-2.5x on all three timed workloads, largest on
`qwen3_5_397b_tp8_prefill_8192` (671 MB of gathered rows) and
`public_two_route_8192`. The shipped SparseCore baseline only reaches
0.35-0.76 TB/s effective of the 2.8 TB/s peak, so a 2-pass TensorCore path
should beat it; this cannot be verified without the device.
