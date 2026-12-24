# flash_attention_fwd — solution notes

## Approach
One hand-written Pallas TPU kernel (`/work/solution.py`).

* Grid `(q_blocks, batch*heads, kv_major_blocks)`. The kv-major axis is the
  reduction axis (`dimension_semantics=("parallel","parallel","arbitrary")`), so
  the running softmax state (m, l, acc) lives in `pltpu.VMEM` scratch and is
  carried across grid steps; output is stored only by the last kv program of
  each q block.
* Blocks fully above the diagonal are skipped (`pl.when`), and the causal mask
  is materialised only in blocks straddling the diagonal (masked / unmasked
  unrolled bodies).
* FA2-style unnormalized accumulation (`acc = acc*alpha + p@v`, one divide at
  the end), base-2 softmax with `log2(e)` folded into the scale, row max per
  128-wide K tile, `p` cast to bf16 for the second matmul.
* Block sizes by static seq length: 128 for seq<=512, else 512, 1024 at 8192;
  kv sub-tile 128 (MXU shape).

## Checks
* `scan_solution.py` clean; `lower_check` clean (all six workloads null, TPU7x).
* Harness `--no-time`: all six workloads error-free (interpret mode, CPU).
* Own float64 refs, six shapes up to 8192: worst error 0.28x tolerance.

## Expected speedup vs 0.1468/0.1141/1.941/3.552 ms baselines
b4_s1024 ~8x, b1_s2048 ~6x, b1_s4096 ~25x, b1_s8192 ~18x (est.: 5-60 us MMA work at 50% MFU).
