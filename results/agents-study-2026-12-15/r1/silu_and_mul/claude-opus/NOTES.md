# silu_and_mul — approach

Pallas TPU kernel (`/work/solution.py`). The packed `gate_up` array is passed twice, with two BlockSpecs:
the gate tile is at column block `j` and the up tile at `j + I/bw`. That way the split is never
materialised and each byte is read from HBM once. Each step computes `silu` in f32 as
`0.5x + 0.5x*tanh(0.5x)` (one EUP op), rounds it to bf16, multiplies by `up` in f32 and rounds once more
(the same roundings as the baseline). Tiles: prefill uses (256, 2432) for Qwen and (256, 2048) for Llama,
about 1.2 MiB per block, which keeps the pipeline fill/drain bubble under 1%. Decode b64 uses (64, 2432),
i.e. 4 steps. Shapes that don't fit the tiling (I not a multiple of 128, tiny token counts) fall back to
the plain-JAX baseline.

Checked: scan_solution passes; lower_check for TPU7x has no errors on any workload; the CPU harness
passes both untimed workloads (including the real layer-18 fixture); extra CPU tests at 520x4864 and
64x9728 with 4σ inputs give a max error of 4.9e-4.

Expected speed: the prefill workloads are HBM-bound and the baseline is already close to the
~2.8 TB/s roofline (0.171 ms ≈ 478 MB / 2.8 TB/s), so I expect about parity, roughly 1.00x. On decode b64
(3.7 MB, roofline about 1.3 µs against the baseline's 3.5 µs), a single pipelined kernel may give
about 1.3–2x. None of this has been measured on a TPU.
