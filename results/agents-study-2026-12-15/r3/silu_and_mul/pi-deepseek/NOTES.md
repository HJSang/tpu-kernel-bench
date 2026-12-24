# silu_and_mul (TPU v7x, single core)

**What I found.** The prefill workloads already run at HBM copy bandwidth
(qwen3_4b_prefill: 478 MB / 0.172 ms = 2.78 TB/s, ~99% of this core's measured
2.8 TB/s copy speed), so a rewrite there can only lose.
The decode workload (64x19456 bf16 = 3.7 MB) runs at only ~1.1 TB/s: it is
latency bound, not bandwidth bound.

**What I did** (`solution.py`, shape-based branch, no autotuning):
* decode-like shapes (`tokens <= 256`, rows % 8 == 0, inter % 128 == 0, bf16):
  a Pallas kernel on a 1-program grid whose body is `pltpu.emit_pipeline` over
  `(8, inter)` row chunks, all input chunks VMEM-buffered (`pl.Buffered(min(n,8))`)
  so the prologue issues every DMA up front and compute streams behind them;
  output 4-deep buffered.
* everything else: plain JAX, the baseline formula (`jnp.split`, silu in f32,
  bf16 round, symmetric multiply).

**Precision.** The Pallas body reproduces the reference exactly: `logistic` in
f32, `g*sig` rounded to bf16, then the bf16 product (one `tpu.logistic`, one
`extf`, one `truncf`, two `mulf`). Interpret-mode comparison vs. an f64
reference: 0 bad elements, 0 ulp difference, including the real layer-18
fixture.

Verified: `scan_solution.py` clean, `lower_check` null on all 5 workloads.
