# silu_and_mul

## Approach
`out = bf16(bf16(silu_f32(gate)) * up)`, gate first.  The op moves exactly 6 bytes of HBM per
output element, so no traffic can be saved.  Two paths, chosen from the static shape:

* **Prefill (tokens > 512): the baseline's plain-JAX expression, unchanged.**  The baselines
  already hit 2.78 TB/s (qwen3) and 2.67 TB/s (llama) against a 2.8 TB/s measured copy
  bandwidth, i.e. XLA's fusion is at the HBM roofline, so any hand-written kernel could only
  be slower.  This path stays bit-identical.
* **Decode (tokens <= 512, 8 | tokens): Pallas TPU kernel.**  One program per (8 rows x 2432
  cols), double-buffered gate/up loads and store, `disable_bounds_checks` (blocks divide
  exactly).  Its Mosaic code is only `extf, tpu.logistic, mulf, truncf, mulf` - one hardware
  logistic - while the baseline's StableHLO lowers silu as negate/exponential/add/**full
  divide**/multiply.  At batch 64 the tensor is 3.7 MB, so prologue plus transcendental cost
  dominates (1.07 TB/s effective): that is the headroom.

## Checked
Scan clean; `lower_check` null on all five workloads; harness `--untimed-only` passes; the
decode shape's four input sets and the real layer-18 fixture pass in TPU interpret mode
(exact baseline numerics).

## Expected
prefill 1.00x / 1.00x (identical path), decode ~1.15-1.35x.
