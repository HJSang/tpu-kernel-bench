# add_rmsnorm

## Approach
`/work/solution.py` branches on the static shapes inside `run`:

* **Small (decode) shapes** — `rows % 8 == 0`, `hidden % 128 == 0` and the tensor fits in a
  1 MiB block (decode: 64x4096 = 512 KiB/ref): one Pallas TPU program (`grid=(1,)`,
  `blocks=(rows, hidden)`, `pltpu.InterpretParams()` only when not on a TPU). It loads `residual`
  and `x` once, computes `h = bf16(res+x)` (bit-exact vs. the f64 oracle), stores `h` (DMA issued
  before the norm so it overlaps), then does the f32 square/reduce/rsqrt/scale and the bf16 weight
  multiply from the VMEM copy of `h`. Traffic is 4 tensor-passes (2 read, 2 write) instead of the
  ~5 of XLA's two-phase fused kernel, which is what the 3.2 us baseline spends its time on.
* **Prefill (8192x4096) and odd shapes** — the baseline's plain-JAX expression verbatim, so it
  compiles to the same kernel and cannot regress. Prefill is already at ~2.8 TB/s of a 256-320 MB
  stream, i.e. at the measured HBM copy bandwidth, so there is no headroom to take there.

## What I checked
`scan_solution.py` (clean), `tkb.lower_check` (all three workloads lower for TPU7x, incl. the
Pallas path), full `harness --no-time` on CPU (all 3 correct; decode via interpret mode) plus a
shape sweep (8/32/64/128 rows x 512..4096) in interpret mode: `h` exact, `out` max err 0.0625,
0 elements outside tolerance. VMEM budget ~5 MiB of the 32 MiB scoped default.

## Expected speed
decode_b64: ~1.4-2x (single fused pass, no second h read). prefill_8192: ~1.0x (same kernel as
baseline). R3 comes from decode; prefill is deliberately left on the baseline path.
