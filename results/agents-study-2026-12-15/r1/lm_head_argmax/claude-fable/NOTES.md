# lm_head_argmax — notes

**Approach.** The baseline already streams the weight at ~3.2 TB/s (b1: 778 MB in 0.242 ms), so the
only slack is the `[batch, vocab]` f32 logits that XLA writes to HBM and re-reads
for argmax/max (b64 costs 0.029 ms more than b1 on Qwen).

- `qwen3_4b_decode_b64`: one Pallas kernel. Grid over 54 vocab slabs `[2560, 2816]` (13.75 MiB,
  double-buffered), MXU bf16 matmul with f32 accumulation, then a strict-`>` tournament over the
  slab's 128-column chunks into a running per-(row, lane) best value/chunk in VMEM; the last step
  reduces the lanes (lowest id on ties). Logits never reach HBM.
- `qwen3_4b_decode_b1`, `llama31_8b_decode_b64`, odd shapes: the baseline's XLA program, unchanged
  (gate: `48*batch >= hidden`). Llama's possible saving (~5%) is inside my uncertainty about Pallas
  streaming speed.

**Checked (CPU only, nothing timed on a TPU).** Harness untimed workload passes; `lower_check` and
`scan_solution` clean; interpret-mode kernel matches the reference on small ragged/single-slab
shapes with planted exact ties and all-negative logits, and matches XLA at the full Qwen b64 shape.

**Expected.** Qwen b64: up to ~1.10x if the kernel streams as fast as XLA — unverified, and it
could be slower. Qwen b1 and Llama b64: 1.00x (same program as baseline).
