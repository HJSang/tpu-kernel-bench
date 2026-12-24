# gemma3_sandwich_norm

**Approach:** a single fused Pallas TPU kernel, tiled over rows (each block holds full rows of
hidden=5376). For each block it reads attn_out and residual once, computes the first RMSNorm in f32,
rounds `post` to bf16, does the residual add and rounds `h` to bf16, writes `h`, then runs the second
RMSNorm on that bf16 `h` while it is still in VMEM and writes `x_ffn`. That follows the baseline's
rounding points exactly. Block sizes: 128 rows for prefill (64 grid steps, about 11 MiB of
double-buffered blocks, VMEM limit raised to 48 MiB) and 16 rows for decode (4 steps, so DMA overlaps
compute). If tokens is not a multiple of 8, the whole array is one block.

**Checks:** the CPU harness passes on odd_tokens. A manual interpret-mode check against the float64
reference at 64x5376 and 256x5376 gave 100% of elements within tolerance. lower_check gives null
errors on all workloads, and scan_solution passes.

**Expected (not measured, no TPU here):** prefill moves 4 x 88 MB = 352 MB, about 0.126 ms at 2.8 TB/s,
against the baseline's 0.19 ms, which probably re-reads `h` from HBM. Expect about 1.3–1.4x. Decode moves
2.75 MB, about 1 µs plus kernel overhead, against the baseline's 5.8 µs. Expect about 1.5–2.5x.
