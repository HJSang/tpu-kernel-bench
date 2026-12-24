# KDA forward + VJP on TPU v7x

## Approach (`/work/solution.py`)

Two hand-written Pallas/Mosaic kernels; no autodiff (the VJP is written by hand,
which is what lets one token recurrence serve both passes).

* Host side (inside `jit`): transposes (H,B,T,d) to a per-batch-lane layout and
  packs q, k, gate, value, dout, beta and the segment id into one
  `(B*TB, NB, 7, H, D)` bf16 array, so a block costs **one** DMA.
* `kda_fwd`: `grid=(B,)`, all heads/segments resident in VMEM (state
  `(S,H,K,V)` fp32), `lax.fori_loop` over `TB = T/16` blocks of `NB=16` fully
  unrolled tokens. Each token keeps the recurrence in fp32 and emits `output`
  and `dquery` (dq is free here: `dq_scaled = dout @ new_state.T`), streaming
  `(decayed_state, residual)` to HBM scratch.
* `kda_bwd`: same layout, blocks/tokens in reverse, reloads that scratch and
  produces dq/dk/dv/dgate/dbeta plus per-batch partials of `da_log`,
  `ddelta_time_bias`. Padding tokens (`segment_ids==0`) are masked per token;
  unused state slots are never selected, so they keep `dfinal_state`.

## Checked

* `tkb.harness --no-time`, all three workloads: `error: null`.
* `tkb.lower_check` (TPU7x) all three: `error: null`.
* `validation/scan_solution.py`: passes.
* Worst rel error vs float64: 5e-3 (bf16 round-off) vs 4e-2 tolerance; also
  verified on extra shapes (odd T, K!=V, all-padding rows).

## Expected speed

`public_training_smoke`: ~0.2-0.4 ms vs 2.99 ms (`chunked_xla`) → **~8x**.
The recurrence has no matmul to amortise, so the win comes from dropping XLA's
per-chunk materialisation and autodiff: 3 tiny MXU ops per token, one 60 KB
load + one 2.4 MB store per 16 tokens, no per-token dispatch.
