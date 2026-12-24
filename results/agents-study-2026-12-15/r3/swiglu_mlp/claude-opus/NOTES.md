# swiglu_mlp solution

**Approach.** Decode (tokens 1 and 64) and odd shapes use the baseline XLA graph unchanged. Decode is pure weight streaming already near HBM peak.
Prefill (tokens a multiple of 1024) uses one fused Pallas kernel. The grid is (token tile tm=1024, intermediate chunk tk). Each step computes gate and up in f32 on the MXU, rounds them to bf16 as HF does, applies silu·up and casts to bf16. It accumulates `h @ w_down[k]` in a resident f32 VMEM accumulator. Intermediates never reach HBM. x is single-buffered. The output goes through a bf16 staging buffer and a manual DMA. VMEM is about 53 MiB (Llama, tk=256) or 49 MiB (Qwen, tk=512),. Weight re-reads per token tile give about 1024 flop/byte, above v7x's ~410 ridge.

**Checked.** I compared against the float64 reference in interpret mode on small shapes with several m and k tiles, ran the harness on odd_tokens, ran lower_check on all workloads (no errors), and ran the scanner (clean). Nothing was run on a TPU.

**Expected.** Decode: 1.0x (same program). Prefill: about 1.1–1.2x, since the baseline reaches about 71–74% of MXU peak and fusing removes the HBM round-trips of the gate/up/h intermediates.
