# scaled_embedding_gemma3 — notes

## Approach
Plain XLA, same gather + bf16 multiply as the baseline, with one change: `lax.gather` is called directly
(`PROMISE_IN_BOUNDS`), so the compare/add/select negative-index wrap that `embedding[ids]` puts in front
of the gather is gone. The HLO is now reshape → gather → multiply. Relies on ids being non-negative
(contract: valid in-range token ids); XLA's gather still clamps.

No Pallas kernel: the baseline already runs at ~19 ns per 10.7 KB row, apparently issue/compute-bound
rather than bandwidth-bound. A fused DMA-gather kernel was a coin flip I could not measure without a TPU,
and a slowdown on either workload costs R2.

## Checked
- `scan_solution.py`: clean. `lower_check`: all three workloads `null`.
- The stock harness check was OOM-killed here (four 2.8 GB tables on 15 GB). I ran the same
  `make_inputs`/reference/`check` one input set at a time: odd_tokens, decode_b64, and prefill at 1024
  tokens (not 8192), two seeds each — all pass, bit-exact against the reference.
- Nothing timed on a TPU.

## Expected speedup (unmeasured)
- decode_b64: 1.0x–1.2x; the removed index op is a fixed cost within a 4.5 µs program. May be zero if XLA
  already folds it.
- prefill_8192: ~1.00x (within noise); 8192-int op is negligible against 156 µs.
