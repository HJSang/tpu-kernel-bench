# causal_conv1d_silu_prefill — notes

**Approach.** Shape-dispatched in `run`:

- `batch > 1`, tokens a multiple of 256 (b8_2048): one fused Pallas pass. Grid `(batch, tokens/256)`,
  blocks `(256, 10240)` bf16 in/out (~23 MiB VMEM, under the default limit). Inside, a `fori_loop` over
  32-token chunks and 80 static 128-lane strips: bf16→f32, Horner over the token shift with three
  `pltpu.roll(·, 1, axis=0)`, f32 accumulate, bf16 round, SiLU as `z / (1 + exp(-z))`, bf16 store. The
  3-token history crosses chunk/block boundaries in a 16-row bf16 VMEM carry, re-seeded from
  `conv_state` at each batch start. `new_conv_state` is a small XLA slice.
- Everything else (b1_8192, the odd short case): the baseline's XLA code unchanged.

**Checked (CPU only, nothing timed on a TPU).** Harness check on `odd_short_batch`; interpret-mode runs
at (2,512,256) and (3,256,10240) matching the baseline bit-for-bit, including block and batch
boundaries; `lower_check` clean on all workloads; `scan_solution` clean. Mosaic's layout passes run only
in libtpu, so the kernel's TPU compile (notably multi-vreg `roll`) is **unverified**.

**Expected.**

- b1_8192: 1.0x (same program as baseline).
- b8_2048: guess 1.3–2x. The baseline takes 2x its b1 time for identical data volume, suggesting extra
  materialised passes; the kernel does one HBM read and one write. Unmeasured — per-op kernel cost on
  v7x is an assumption.
