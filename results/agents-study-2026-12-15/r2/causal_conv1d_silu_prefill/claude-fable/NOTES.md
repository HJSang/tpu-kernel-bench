# Notes

**Approach.** Shape dispatch in `run`:

- `batch >= 2` (b8_2048): one fused Pallas pass. Grid `(batch, tokens/256)`; each step DMAs a
  `(256, 10240)` bf16 block in and out. Inside, a `fori_loop` over 16-row chunks and
  a static loop over 512-channel strips keeps intermediates small. The shifted taps come from
  `pltpu.roll` on a `(24, 512)` f32 window whose first 8 rows are history carried in a VMEM scratch
  (seeded from `conv_state` per batch). Same math as the baseline; `raw` is never materialized.
- batch 1 and small shapes: the baseline XLA program, unchanged.

**Checked (CPU only; nothing timed or compiled on a TPU).** Scan clean; `lower_check` null on all
workloads; harness passes `odd_short_batch`. The full harness run at timed shapes ran out of sandbox
memory, so I checked the b8 shape with my own interpret-mode script, one input set: 0 elements out of
tolerance, state exact.

**Expected.**

- b1_8192: 1.0x by construction; an untimed kernel there could cost R2.
- b8_2048: about 2–4x: the baseline takes twice its b1 time for the same element count, and the kernel
  moves the data once.

**Risk.** Mosaic never compiled this kernel; `pltpu.roll` across vreg rows is the least certain op.
