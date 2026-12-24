# qwen3_4b_layer_decode — solution notes

## Approach
Plain JAX/XLA (no Pallas), same math and bf16 rounding points as `baseline.py`, but with the two
pure-waste traffic sources removed from the attention:

1. The baseline does `concatenate([k_cache, k_new])` and the same for `v_cache`, i.e. it copies both
   full `[B, capacity, 8, 128]` caches to HBM and then reads them (profiler: ~830 MB for b8,
   ~3.2 GB for b64 per call). I never concatenate: the new token is folded in as the first element of
   a flash-decoding online softmax (`m`, `l`, `acc` initialised from it), so each cache is read once,
   in place, in static power-of-two blocks (512 slots, clipped to a divisor of `capacity`).
2. No `[B, H, capacity]` float32 score matrix and no bf16 probability matrix are written to HBM; the
   scores/mask/softmax/`p @ v` stay in registers inside one unrolled block loop (16/8 blocks). Static
   slices feed the two batched dots directly (HLO: no `transpose`, no `copy`, no `concatenate`).

Projections, QK-norms, RoPE and the MLP are the baseline's ops verbatim, so `new_k`/`new_v` are
bit-identical to the baseline.

## Checked
- `scan_solution.py` clean; harness correctness (`--untimed-only`) passes.
- CPU float64-reference checks at cap 64/256/384 and at both timed shapes (several seeds): worst
  element 0.49 of the tolerance limit, zero elements outside (baseline is 0.86).
- `tkb.lower_check`: all three workloads lower for TPU7x with `null` errors.

## Expected
Traffic drops 830 MB → 470 MB (b8) and 3.2 GB → 1.28 GB (b64), flops unchanged: expect ~1.5x on
b8_ctx8192 and ~2.0–2.4x on b64_ctx4096. Skipping cache blocks past each row's `seq_lens` (a further
1.8x on KV bytes) needs per-row dynamic loops; left out to keep one static, low-risk program.
