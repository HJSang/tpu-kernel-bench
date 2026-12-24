# gemma3_sandwich_norm — approach

One fused Pallas TPU kernel, gridded over token rows with full-width (tm, 5376) blocks. Each step reads
attn_out and residual once, computes RMSNorm #1 in f32 (sum of squares, rsqrt, times 1+w), rounds
`post` to bf16, adds the residual in f32 and rounds to bf16 (h, matching the contract), then RMSNorm #2
on h from VMEM, writing h and x_ffn. Weights are passed as (1, H) bf16 (free reshape), so there are no
extra XLA ops. Tiles: tm=128 rows for prefill (64 pipelined steps, ~1.4 MiB per block, 48 MiB VMEM
limit), tm=32 for decode b64 (2 steps), full block for odd shapes.

Checked: CPU interpret correctness on odd_tokens (harness) plus 64- and 512-token shapes vs the float64
reference (0 elements outside tolerance), TPU v7x lowering for all workloads, solution scan.

Expected: the op is HBM-bound, 4 x 88 MB = 352 MB for prefill -> ~0.126 ms at 2.8 TB/s vs baseline
0.19 ms (XLA appears to re-read h between two fusions): ~1.4x. Decode (2.75 MB) should be ~2-4 us vs
5.8 us since everything happens in one launch: ~1.5-2x.
