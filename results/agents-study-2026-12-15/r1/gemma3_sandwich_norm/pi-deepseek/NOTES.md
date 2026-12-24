# gemma3_sandwich_norm — fused sandwich RMSNorm

## Approach
Baseline emits ~3 XLA kernels moving 6 arrays (~528 MB at 8192 tokens).
`solution.py` emits **one** Pallas TPU kernel (grid `tokens / R`), each program
owning `R` whole hidden rows so tiles are DMA-contiguous. All math stays in
VMEM: norm1 (f32, `1/hidden` + 1e-6, `rsqrt`) → residual add in f32, truncated
to bf16 (= output `h`, stored once) → norm2 from that value. Traffic is 4
arrays, not 6; ~14 shared vector ops per element.

`R = 64` when tokens >= 512, else 32 (decode b64 → 2 programs), grid kept exact
by `while tokens % R: R //= 2`. Activation windows use `pl.Buffered(2)`, so XLA
double-buffers the copies: the next tile's load overlaps this tile's math and
the previous store; weights are synchronous 1-D windows. Tiles (R,5376) and
(5376,) divide by (8,128); ~16 MiB VMEM. Odd shapes use an exact plain-JAX path
(untimed only).

## Checks
`scan_solution.py` clean; `tkb.lower_check` lowers for TPU7x, no errors;
`tkb.harness --no-time` (all workloads, CPU interpret) passes, worst
error/tolerance 0.31 (`x_ffn`), 0.29 (`h`).

## Expected
decode b64: 6.9 MB, one kernel vs 5.79 µs → ~2x. Prefill 8192: 352 MB vs 528 MB
→ ~1.3-1.4x.
