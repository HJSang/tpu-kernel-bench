# Notes: rmsnorm_one_plus_w_gemma3

## Approach
- **qk_norm (65536x128, hidden = one 128-lane vector)**: Pallas TPU streaming kernel.
  One program runs `pltpu.emit_pipeline` over row blocks of 256 rows (32768 elements =
  64 KiB, a fully contiguous HBM window), with `Buffered(8)` input slots (7 prefetch
  copies in flight) and `Buffered(4)` outputs, so copies and compute overlap. Weight is
  a trivial-window input, copied to VMEM once before the loop.
  Math stays float32: `rsqrt(sum(x^2)/H + 1e-6)`, then `x * scale * (1 + w)`, one bf16
  rounding. This shape is where plain XLA is furthest from peak (0.85 TB/s measured).
- **decode_b64 (64 rows) and prefill_8192 (wide rows)**: the baseline's plain-JAX
  formulation, unchanged (parity; wide-row RMSNorm already runs at ~2 TB/s there).

## Checked
- scan_solution clean; lower_check lowers every workload for TPU v7x.
- CPU harness --untimed-only passes; interpret-mode numerics (patched TPU info) at the
  exact timed shape 65536x128: worst error 0.016 (2 bf16 ulp), 0 of 8.4M outside
  rtol/atol 0.02. Also 1024x128, 8192x128, plus the plain paths.
- VMEM use ~1 MiB; 12 DMA semaphore slots.

## Expected speedup
- qk_norm: 1.5-2.5x (39.7 us -> ~16-26 us); the only timed workload I changed.
- decode, prefill: ~1.0x (same code as the baseline).
