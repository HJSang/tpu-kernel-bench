# attention_prefill_gqa — notes

**Approach.** One fused flash-attention Pallas kernel (online softmax). Grid = (batch × KV head × sub-group
of 4 query heads, 256-token query block). The 4 heads are stacked into one [1024,128] MXU operand; K/V of
the KV head stay in VMEM. An in-kernel dynamic loop visits only key blocks at or below the causal
diagonal, four 256-key blocks per row-statistics update; only the diagonal block is masked. Scores are
rounded bf16 → scaled → bf16, softmax in f32, p cast to bf16 for the MXU; normalisation is applied after
`p @ v`. T=37 uses the baseline XLA path.

**Checked (CPU only).** Scanner clean; `lower_check` null on all workloads; the full harness correctness
check (`--no-time`, interpret mode, four input sets) passes on all four workloads; max error ≈ 0.4×
tolerance, like the baseline. Not verified: Mosaic compile on the device, VMEM use (estimated < 20 MiB,
limit 48 MiB), any timing.

**Expected speedup (unmeasured estimates).** The kernel computes ~53–56% of the score elements and writes
no score matrix to HBM. Baseline at 8192 looks HBM-bound: expect ≥2×. At 2048 (Llama, Qwen): ~1.3–1.8×.
Risk: slower Mosaic per-element codegen than XLA's would erase the 2048 gains.
