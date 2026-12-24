# rope_yarn_gptoss — one fused Pallas TPU kernel

## Approach
`baseline.py` runs three XLA kernels: cos, sin, then one fusion *per tensor* for the
rotation. The op is HBM bound (8192 tokens: 144 MiB of q/k traffic, only 512 KiB of
cos/sin), so everything fuses into **one `pl.pallas_call`** over token blocks:

* per block of `B` tokens, `phase = pos[:,None] * inv_freq` in f32, `cos/sin *
  attention_factor` rounded to bf16 **in-kernel** (never touches HBM);
* 64-wide coefficient rows (`cos` repeated, `-sin | +sin`) give
  `out = x*c + roll_half(x)*s` for q and k — no slice/concat of the big tensors;
* `pl.Buffered(2)` on every window so the compiler pipelines the grid loop, overlapping
  DMA with compute and store.

Block size comes from `q.shape[0]`: one block for ≤256 tokens (T=37, 64 → grid 1);
128-token tiles for T=8192 (grid 64, ~8 MiB VMEM). Other token counts use a
baseline-shaped plain-JAX path.

## Checks
`scan_solution.py` OK; `lower_check` all `null` on TPU7x; harness correctness (4 sets x 3 workloads, seeds 0/1/2) clean.

## Expected
* prefill 8192: 1.4–1.9x — one kernel, trig hidden under DMA; floor ≈52 µs.
* decode b64: 2–3x — 3 launches → 1, ~1.2 MiB total.
