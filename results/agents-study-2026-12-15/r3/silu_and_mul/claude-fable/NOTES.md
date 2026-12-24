# silu_and_mul — notes

**Approach.** `solution.py` is the baseline's single XLA fusion (split, f32 SiLU, bf16 round, bf16
product). I did not ship a different kernel, and I do **not** expect a speedup.

**Why.** The op must read 2N and write N bf16 elements. From the baseline table that traffic is
478 MB in 0.1719 ms = 2.78 TB/s (Qwen prefill) and 352 MB in 0.1318 ms = 2.67 TB/s (Llama prefill),
i.e. at the stated ~2.8 TB/s HBM bandwidth: memory-bound, already fused, no bytes to remove. Decode
(3.7 MB, 3.48 µs) is dominated by ~2 µs of fixed cost. With no TPU here I could not measure anything,
and a Pallas pipeline can only add per-block DMA overhead to a saturated stream; a 2% loss on any
workload drops the rung. Cheaper sigmoid approximations either need exp-level work anyway (poles at
±iπ) or lean on the loose tolerance and break the precision contract, so I rejected them.

**Checked (CPU only).** Harness correctness on both untimed workloads: pass. `lower_check`: all five
workloads lower for TPU7x. `scan_solution.py`: clean. StableHLO text identical to `baseline.py` at all
workload shapes.

**Expected.** ~1.00x on all three timed workloads (R2, not R3). Untested idea: Llama runs ~4% slower
per byte than Qwen; cause unknown, could not investigate without a device.
