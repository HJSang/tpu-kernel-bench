# lm_head_argmax — notes

**Approach.** The op is HBM-bound: the baseline streams the weight at ~3.2 TB/s at batch 1. At batch 64
it is ~0.03 ms slower, which matches writing the float32 logits to HBM and reading them back for
argmax and max. So:

- `batch 64` (both models): one Pallas kernel. Grid over vocab slices (3072 columns for Qwen, 2048
  for Llama, ~16 MB per buffer, `vmem_limit_bytes` 56 MiB), MXU matmul with f32 accumulation, running
  per-column max and first block index in VMEM scratch, one max/min reduction on the last step.
  Logits never reach HBM. The partial last block is masked to `-inf`; ties resolve to the lowest id.
- `batch 1` and the small workload: the baseline code unchanged (nothing to save).

**Checked (CPU only).** Harness small workload passes; `lower_check` is clean for all four shapes;
`scan_solution` is clean. The kernel in interpret mode matches a float64 oracle at the full Qwen
and Llama b64 shapes, with winners planted at block edges, the last column and a cross-block tie.

**Not checked.** Nothing ran on a TPU: Mosaic compilation, VMEM fit and all timings are unverified.

**Expected.** b1: 1.00x (same program). Qwen b64: ~1.05–1.10x. Llama b64: ~1.03–1.07x. These
assume Pallas' strided DMA streams as fast as XLA's matmul; if it is more than ~7% slower, the b64
workloads lose instead.
