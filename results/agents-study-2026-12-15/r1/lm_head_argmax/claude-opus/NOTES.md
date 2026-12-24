# lm_head_argmax

**Approach.** For batch ≥ 8 (multiple of 8) and a large vocab: one Pallas kernel with a 1-D grid over vocab
tiles (2048 columns for Qwen H=2560 ≈ 10 MiB, 1024 for Llama H=4096 = 8 MiB, double-buffered). Each step does
bf16×bf16→f32 MXU matmuls in 512-column chunks. It folds each 128-lane slice into a running per-lane
max and chunk id held in VMEM scratch, using strict `>` so the lowest id wins ties. Only the ragged last tile
masks columns ≥ vocab. The cross-lane argmax runs once, at the last step. No logits are written to HBM. Batch 1
and the small or odd correctness shape use the baseline XLA path, which already streams the weight at about 3.2 TB/s.

**Checked.** Exact tokens and max-logit error ≤ 2e-6 against the float64 reference on both b64 shapes, in
interpret mode. I also checked forced exact ties across tiles and lanes, the CPU harness on all workloads,
`lower_check` (all null) and `scan_solution`.

**Expected.** qwen b1: about 1.0× (same XLA program). qwen b64: about 1.08–1.10×. The baseline reaches only
2.87 TB/s there against 3.2 TB/s at b1, and the fused kernel should stay weight-stream-bound (≈0.245–0.25 ms).
llama b64: about 1.0–1.05×. The baseline is already at 3.06 TB/s. I did not time any of this on a TPU.
