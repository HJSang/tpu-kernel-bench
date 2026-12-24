# moe_router_topk_decode — notes

**Approach** (`/work/solution.py`, one fused Pallas kernel per shape, sigmoid formula identical to shipped):

- **T=16 (8≤T≤32, T%8==0):** new "two-level" selection with ONE cross-lane reduction per round instead of two. State = current level `m` and next level `n` (order-preserving int32 images of `choice`). One int32 `min` over a row-stacked `[2T,E]` array returns the lowest tied packed (id, score) key at `m` (or at `n` if `m` is exhausted) plus the level below `n`. 17 reductions vs 33; exact for any finite inputs.
- **T=1:** shipped rank path, but id and weight packed into one key: one gather reduction and one transpose instead of two.
- **T=64 / other:** shipped rounds; weight total accumulated in-loop (no final cross-lane sum), dead last mask dropped.

**Checked (CPU only, nothing timed):** harness correctness on all six workloads, TPU lowering for all shapes, scan clean, plus adversarial tests (all-tie, few levels, huge/negative/cancelling biases, saturated logits) at T=1,8,16,32,64: ids exact, weights ~1e-7.

**Expected (unmeasured guesses):** shipped timings suggest per-round cost is T-independent, i.e. reduction-bound. If so T=16 ≈ 1.3–1.8×; T=1 and T=64 ≈ 1.00–1.05×. Risks: T=16 could be slower if elementwise work dominates; `concatenate` axis 0 / row-slice of the reduced column are not in the shipped kernel and are unverified by Mosaic here.
