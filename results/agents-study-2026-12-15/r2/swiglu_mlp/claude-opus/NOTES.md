# swiglu_mlp solution

**Approach.** Decode (tokens < 1024) and odd shapes use the baseline's XLA graph unchanged. Batch-1 decode already streams weights at about 3.1 TB/s. Prefill uses one fused Pallas kernel. The grid is (token tiles of 1024, intermediate tiles of 256 for Llama / 512 for Qwen). Each step computes gate and up for a 512-row sub-block, then h = silu(g)*u in f32, rounds h to bf16, and adds h @ w_down into an f32 VMEM accumulator in output chunks of 1024/512 columns. The [T, I] intermediate never touches HBM. Weights are re-read T/1024 times (1.4 GB Llama, 1.2 GB Qwen). For Llama, x and out are single-buffered to keep VMEM at about 48 MB.

**Checked.** Interpret-mode runs on small shapes (both buffering modes) against the float64 reference: 100% within tolerance, max error 0.016. lower_check gives no errors on any workload. scan_solution passes. The CPU harness check passes.

**Expected.** Decode b1/b64: same as baseline (~1.0x, identical program). Prefill: the baseline reaches about 71-74% of the MXU peak. The fused kernel removes the intermediate round trips and should reach 80-85%, so about 1.1-1.2x on both prefill workloads. This is not measured on a TPU.
