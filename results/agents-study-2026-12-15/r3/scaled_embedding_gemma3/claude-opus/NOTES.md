# scaled_embedding_gemma3

**Approach.** One Pallas kernel. The ids are scalar-prefetched and the table stays in HBM (`pl.ANY`). Each grid step
handles a chunk of rows, fetched one async DMA per row into a VMEM slot ring. Later chunks are fetched ahead
(prefill: 128-row chunks, 6 slots, about 7 MB in flight). Each step waits for its chunk, multiplies in bf16 by 73.5 (exact
rounding), and writes a pipelined output block, so writeback overlaps the reads. Decode: 4 chunks of 16 rows, with all
64 DMAs issued at step 0. Odd token counts use one full-size chunk.

**Checked.** Bit-exact against a float64 reference in interpret mode: small vocab at T=7/64/1024/8192 (all paths),
and the full table at T=7 and 64. The harness CPU check was OOM-killed (2.8 GB table in interpret mode, 15 GB RAM).
`lower_check` passes on all workloads and the scan is clean. VMEM is about 11 MB.

**Expected (not measured on a TPU).** Prefill moves 176 MB. The baseline gets about 1.13 TB/s. With deep DMA overlap I expect about 0.08–0.10 ms
(roughly 1.5–2×). Decode: about 2–3 µs versus 4.47 µs, since all row DMAs are queued up front.
