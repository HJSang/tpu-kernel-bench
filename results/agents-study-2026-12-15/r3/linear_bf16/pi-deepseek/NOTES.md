# linear_bf16

## Approach
Roofline per workload (TPU v7x TensorCore: 1155 TFLOP/s bf16, ~3.7 TB/s peak, 2.8 TB/s
measured copy): the four prefill/tall shapes are compute bound and plain JAX already sits
at ~78% of bf16 peak (practical peak), so they keep XLA's `jnp.dot`.

`llama31_8b_o_proj_decode_b64` (64x4096x4096: 34.5 MB weight traffic, 3.7 GFLOP) is
memory bound, yet the baseline moves it at only 2.24 TB/s — ~1.5x headroom. For skinny
shapes (`m <= 128`, dims tile exactly: exactly this workload) I emit a Pallas kernel: one
program, `dimension_semantics=(parallel, arbitrary)`, K walked in 16 double-buffered steps
whose weight tile (256x4096) is a fully contiguous 2 MB DMA, f32 accumulator (64x4096)
resident in VMEM, output stored once at the last k step. ~5.6 MiB VMEM.
`qwen3` decode stays on XLA: it already streams at ~3.3 TB/s and N=151936=2^7*1187 admits
no tile that avoids re-reading x.

## Checks
`scan_solution.py` clean; CPU harness: all 6 workloads `error: null` (o_proj runs the real
Pallas kernel in TPU interpret mode, four input sets against the f64 oracle); `lower_check`
for TPU7x at every shape: all `null`.

## Expected
o_proj decode ~10-12 us vs 15.4 us => ~1.3-1.5x; other four: parity.
