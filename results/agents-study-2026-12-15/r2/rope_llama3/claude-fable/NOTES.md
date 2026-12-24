# rope_llama3 — notes

**Approach** (`/work/solution.py`, chosen from shapes only)

- Prefill (tokens >= 1024, multiple of 256): one single-pass Pallas kernel for q and k, 256 tokens per
  grid step. `rotate_half` is a lane roll by 64, so per token `out = x*cos + pltpu.roll(x, 64)*sin_signed`
  in f32, one rounding to bf16. The cos / signed-sin tables ([T,1,128]) come from XLA with signed
  frequencies (cos even, sin odd): no slice/negate/concat pass over the 84 MB of q/k.
- Decode / small: the baseline's XLA formulation, but the frequency table is a NumPy constant (the
  baseline keeps an iota/pow/select chain and an angle concat on device).

**Checked (CPU only)**: harness correctness on all three workloads (prefill through Pallas interpret
mode), mutants rejected, scan clean, TPU lowering clean. Kernel MLIR uses only load, extf, broadcast,
mulf, addf, dynamic_rotate, truncf, store.

**Expected, not measured**

- Prefill: ~1.5-2.5x if the baseline's 0.238 ms is extra memory passes (it is 4x off the 168 MB /
  2.8 TB/s bound). If the baseline is VPU-compute-bound instead, the f32 kernel (~40 vector ops per
  token) could be no faster, or slower: the main risk.
- Decode: about 1.0-1.15x (fewer device ops, same structure).
