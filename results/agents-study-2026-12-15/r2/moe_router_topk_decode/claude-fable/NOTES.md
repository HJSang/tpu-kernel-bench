# moe_router_topk_decode notes

**Approach.** One Pallas kernel, picked from shapes only.

- T=1 (and T not a multiple of 8): the upstream kernel formulations, inlined unchanged
  (rank path for T=1). Expected parity with `shipped` on `kimi896_decode_t1`.
- T % 8 == 0 (T=16, T=64, and the T=8 tie check): new round loop with ONE cross-lane reduction
  per round instead of two. `choice` is mapped to an order-reversing int32 `n`; each round stacks
  three row sets (lowest tied key, negated highest tied key, next distinct level) along rows and
  takes a single int32 min. "Another expert still tied" = lowest != highest key, so the next level
  is known without a second serial reduction. 17 serial reductions instead of 32.

**Why it should be faster.** Baseline T=64 costs only 13% more than T=16, so rows in a reduction
are nearly free and time is dominated by the serial reduction chain, which is halved here.

**Checked (CPU only, nothing timed on a TPU).** Harness untimed workloads pass; `lower_check`
clean for all six shapes; scan clean; own stress test at T=8/16/64 (margin, tie, heavy ties,
negative/zero/-0.0 choices): ids exact, weights within 1e-7 of the reference.

**Expected (estimates, unmeasured):** t1 ~1.0x; t16 ~1.3-1.6x; t64 ~1.15-1.4x.
Risk: if device cost scales per reduced row rather than per reduction, t64 could regress.
