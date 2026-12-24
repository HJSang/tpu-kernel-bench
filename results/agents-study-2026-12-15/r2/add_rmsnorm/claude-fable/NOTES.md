# add_rmsnorm notes

**Approach.** Prefill (rows >= 1024, hidden % 128 == 0): one Pallas TPU kernel, grid over 256-row
blocks (16 MiB VMEM double-buffered). Each block is processed in 16-row chunks, tile by tile:
pass 1 does the native bf16 add, stores `h`, accumulates f32 sums of squares (4 accumulators, one
lane reduction per chunk); pass 2 re-reads `h` from VMEM, scales in f32, rounds to bf16, multiplies
by the bf16 weight (pre-broadcast to 16 rows in XLA). HBM traffic is 2 reads + 2 writes instead of
the baseline's roughly 6 reads + 2 writes. Decode and odd shapes keep the baseline's plain-JAX code
unchanged.

**Checked (CPU only, no TPU here).** Harness `odd_rows` passes; `lower_check` null on all three
workloads; scan clean; interpret-mode runs against `reference.py` pass at 8192x4096, 1024x4096 and
several small multi-block shapes. Not verified: libtpu Mosaic compile (layouts, native bf16
add/mul) and any timing.

**Expected.**
- `llama31_8b_prefill_8192`: estimate 1.3-2x faster (about 55-90 us vs 114 us) if the baseline is
  HBM-bound as its time suggests; unmeasured, and it could lose if kernel compute is the limit.
- `llama31_8b_decode_b64`: 1.0x by design (identical program to the baseline); I had no evidence
  a Pallas kernel beats 3.2 us there.
