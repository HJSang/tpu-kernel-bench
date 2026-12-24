# scaled_embedding_gemma3

**Approach.** A Pallas TPU kernel. `ids` are scalar-prefetched into SMEM and the table stays in HBM
(`pl.ANY`). Each grid step handles a block of `tb` tokens (256 for prefill, 16 for decode). It issues
one DMA per row, HBM row to a VMEM slot, with all of a slot's DMAs signalling one semaphore. It then
does a single whole-slot wait (the same pattern as Pallas `paged_attention`), computes `bf16(f32(x)*73.5)`
in VMEM, and writes out through the normal double-buffered output BlockSpec. Slots are multi-buffered
(3 slots for prefill; for decode all 64 rows are issued in step 0), so gathers for the next blocks overlap
compute and writeback. Odd token counts pad `ids` with 0 and rely on Pallas's partial last output block.

**Checked.** The output matches the float64 reference exactly (max error 0) for T = 7, 64, 200, 2100 and
8192 (vocab 4096), and for T = 7 and 64 with the full 262208-row table, in interpret mode. `lower_check`
gives null errors on all workloads, and `scan_solution` passes. The full harness is OOM-killed in this
15 GB sandbox, and so is the baseline.

**Expected.** Prefill moves 176 MB (read plus write), about 63 µs at 2.8 TB/s, against the baseline's 156 µs.
I expect about 1.5–2x, as long as issuing 8192 row DMAs is not the bottleneck. Decode (64 rows, 1.4 MB)
is latency-bound, so I expect about 2.5–3.5 µs against 4.47 µs.
