# qwen3_30b_a3b_layer_decode

**Approach.** Keep the baseline's exact bf16 rounding points (same `mm`/einsum with
f32 accumulation + bf16 cast, same rms_norm/rope/silu) so the numerics track the
float64 oracle, and change only the two structures that make the baseline slow:

1. **MoE.** The baseline does, per expert, a `nonzero` + per-token loop with two
   matrix-*vector* products per (token, expert) pair — it re-streams a 6.3 MB +
   3.1 MB expert matrix for every token assigned to it (~4.8 GB of HBM traffic at
   b64) and runs hundreds of tiny dynamic ops. Instead I run 128 unrolled dense
   `dot(f[B,2048], w_gate_up[e])` / `dot(hid, w_down[e])` matmuls (Python loop at
   trace time, static weight slices so each streams straight from HBM into the
   MXU) with a per-expert routing weight column that is exactly 0 for tokens that
   did not pick `e`. Summing 0 in bf16 is exact, so the bf16 accumulation is still
   in ascending expert-id order as the contract requires. Traffic is now the full
   expert table once: 1.21 GB, i.e. ~0.43 ms at 2.8 TB/s, independent of batch.
2. **Attention.** No `concat` of cache+new-K/V (the baseline copies 268 MB at b64);
   the new token is attended as one extra score column and one extra PV term, the
   poison slots are masked before softmax (never read numerically), and the cache
   is attended in place.

**Checked.** CPU `tkb.harness` correctness on all three workloads, 4 input sets
each, seeds 0 and 7 — every `error` is null. Error margins on `odd_batch` are
0.26–0.31x of the tolerance limit (baseline: 0.23–0.33x); `new_k`/`new_v` are
bit-exact. `scan_solution.py` and `lower_check` (TPU7x, all shapes) are clean.

**Expected speed.** Weights dominate: ~1.0–1.2 ms total at b8 (baseline 3.446 ms,
~3–6x) and ~0.8–1.0 ms at b64 (baseline 8.628 ms, ~9–11x); attention adds ~0.2 ms
at b64 from the 268 MB cache read. Gains come from removing the baseline's
per-token matvec loop and its cache concat; both workloads should clear the 1.02x
noise threshold by a wide margin.
