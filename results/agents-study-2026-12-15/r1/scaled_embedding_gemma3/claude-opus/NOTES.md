# scaled_embedding_gemma3

**Approach:** one Pallas TPU kernel. The ids are scalar-prefetched into SMEM and the 2.8 GB table stays in HBM (`pl.ANY`). Each grid step handles a block of rows: 256 for prefill (32 steps), all 64 for decode. For each row it starts a DMA from HBM to VMEM, double-buffered, so the rows for block i+1 are fetched while block i is scaled and written out. The scale is a bf16 multiply by 73.5, and the output BlockSpec pipeline writes the result back. Ids are clamped before each DMA. Token counts that fit no block size fall back to the XLA baseline (no workload hits this).

**Checks:** bit-exact against `reference.py` on CPU interpret mode for 7, 64 and 1024 tokens (1024 = 4 pipelined blocks), with a 5000-row vocab. The real harness check gets OOM-killed here: the 2.8 GB table is too big, and the baseline fails the same way. `lower_check` passes at all three workloads and `scan_solution` is clean. VMEM use is about 11 MiB.

**Expected:** prefill moves about 176 MB, so the floor is about 63 µs at 2.8 TB/s; the baseline takes 156 µs. I expect about 75–90 µs (~1.8x), limited by issuing 8192 row DMAs. Decode moves about 1.4 MB, so it is dominated by launch overhead plus 64 DMAs. I expect it to roughly match the baseline's 4.5 µs, perhaps slightly better, but this is the uncertain one.
