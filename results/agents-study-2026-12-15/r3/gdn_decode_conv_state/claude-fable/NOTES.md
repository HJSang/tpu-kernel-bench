# gdn_decode_conv_state — notes

## What is delivered
`/work/solution.py` is the plain-JAX XLA path, identical to `baseline.py`. I did not
produce a faster kernel within the time limit.

## Why
The shipped Tokamax kernel is the fastest baseline on all three workloads, and it cannot be
imported. Beating it on `mixed_8_decode_3_prefill` (520 tokens in 61 µs) needs a chunked
prefill solve inside a Pallas kernel; a token-sequential kernel would be several times slower
there. I could not write and validate that blind (no TPU, Mosaic compile unverifiable) in
45 minutes, and a decode-only Pallas kernel would add compile risk without lifting the rung.

## Checked
- CPU correctness on both untimed workloads: `error: null`.
- `tkb.lower_check`: all five workloads lower for TPU v7x.
- `scan_solution.py`: clean.
- Not run: the timed workloads, anything on a TPU.

## Expected result
R1 only. No speedup on any timed workload; expect slower than `shipped` on all three
(XLA token scan plus full-state functional scatters), so R2 is not expected.

## Design I would pursue next
One Pallas kernel with a grid over slots: single HBM pass over the recurrent state, MXU
`[q;k] @ S`, chunked solve for prefill.
