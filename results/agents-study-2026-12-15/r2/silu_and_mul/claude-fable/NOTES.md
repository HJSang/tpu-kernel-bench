# silu_and_mul notes

**Approach.** `solution.py` is the baseline's single fused XLA pass on every shape. No Pallas kernel
is shipped.

**Why.** The op must read `gate_up` and write `out` once. The baseline already does that at the HBM
rate: Qwen3 prefill moves 478 MB in 0.1719 ms = 2.78 TB/s (device: ~2.8); Llama prefill 352 MB in
0.1318 ms = 2.67 TB/s. A kernel moves the same bytes through the same DMAs, so it can only tie or lose
there. Decode (3.7 MB, 3.5 us) looks dominated by fixed per-program cost, which a kernel also pays.
With no TPU here, a kernel would be an untimed gamble against a rung that punishes one regression.

**Checked.** Scan clean; both CPU correctness workloads pass; lowers for TPU7x at all five shapes;
exported StableHLO is identical to the baseline's at every shape.

**Expected speedup.** 1.00x on all three timed workloads (R2, not R3). Nothing was timed on a TPU.

**Not shipped.** `untimed_candidates/pallas_decode.py`: an 8-step pipelined Pallas kernel for the
decode shape. It passes interpret-mode checks and lowering but has never run on a TPU; win and loss
look about equally likely.
