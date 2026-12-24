# lm_head_argmax notes

**Approach.** Baseline timings imply the XLA dot is already a pure weight stream (~3.2 TB/s at b1), so
b1 (and unaligned shapes) keep the baseline XLA path unchanged. At b64 the baseline also writes and
re-reads the `[64, vocab]` f32 logits (~0.02–0.03 ms). There I use one fused Pallas kernel: `lm_head`
streamed in column blocks (2 concurrent DMA streams, ~8 MB blocks, 46/63 grid steps, ~33 MB VMEM,
limit raised to 56 MiB), bf16 MXU matmul with f32 accumulation, then each 128-column logit tile is
folded into a running `(64,128)` max / tile-id state with compare+select only. Logits never touch HBM.
A tiny XLA epilogue reduces the state (lowest id on ties). Ragged last block is handled statically.

**Checked (CPU only, no TPU available).** scan_solution clean; lower_check null for all workloads;
harness untimed workload passes; interpret-mode runs at full shape for all three timed workloads pass
`harness.check` against the reference; small ragged/tie cases pass.

**Expected (unmeasured).** b1: 1.00x (same program). Qwen b64: ~1.05–1.10x; Llama b64: ~1.03–1.07x,
if Pallas DMA streaming matches XLA's read rate. Risk: if Mosaic's stream or matmul is >5% less
efficient than XLA's, the b64 workloads could be slower than baseline.
