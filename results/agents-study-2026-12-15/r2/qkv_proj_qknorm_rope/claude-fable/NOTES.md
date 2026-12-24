# qkv_proj_qknorm_rope — notes

**Approach.** Shape-based branch in `run`:

- `tokens >= 1024` and divisible by 256 (prefill): the three projections stay on XLA's MXU path
  (same `dot -> bf16` graph as the baseline). All Q/K post-processing — per-head RMSNorm, norm weight,
  split-half RoPE, with every bf16 rounding point of the contract — runs in ONE fused Pallas kernel:
  256-token blocks, inner `fori_loop` over 16-row chunks, one 128-lane head per vreg, lane reduction for
  mean-square, `pltpu.roll(.., 64)` for rotate_half with the sign folded into the sin table. RoPE
  tables are computed on the 64 distinct frequencies only. ~10 MiB VMEM (default limit).
- otherwise (decode b64, odd sizes): the baseline graph unchanged, since it is weight-streaming bound.

**Checked (CPU only, no TPU here).** Harness `odd_tokens` passes; fused path in interpret mode at
512/1024 tokens passes the harness check (99.99% of q/k elements bit-equal to the reference, worst
error 0.36x tolerance); `lower_check` clean for all workloads; `scan_solution` clean.

**Not verified.** Mosaic compile on real hardware and all timings — nothing was measured on a TPU.

**Expected.** Prefill: ~1.05–1.2x (guess: replaces several XLA HBM passes over 84 MB of Q/K with one
pass; matmul time unchanged). Decode: 1.0x (identical program to baseline).
