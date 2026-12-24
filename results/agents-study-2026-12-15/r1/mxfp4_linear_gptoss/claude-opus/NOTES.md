# mxfp4_linear_gptoss

**Approach.** One Pallas kernel: in-kernel dequant, then a bf16 MXU matmul (f32 accumulate). `w_blocks` is bitcast for free to int32 words. Nibble p of word w is input 8w+p, so the weight splits into 8 "planes" that need only elementwise integer ops: build the f32 bit pattern of the e2m1 value, times 2^(s-127). Each plane is padded from 360 to 384 lanes and written 128-aligned into a VMEM scratch `[tn, 3072]`. x is permuted and padded to the same column order in XLA. The kernel does one NT dot with K=3072, rounds to bf16, then adds the bias. Grid (n, m), m innermost: each n tile is dequantized once and reused across m tiles.

**Checked.** Interpret-mode odd_tokens and a reference comparison (tokens 64/1024, n 2880/5760, incl. partial n blocks): 0 mismatches. lower_check passes on all workloads, and scan_solution passes.

**Expected (not measured on a TPU).**
- decode_b64: weight streaming plus VPU dequant, roughly 15–30 µs against 639 µs, so >10x.
- gate_up_prefill: about 136 GFLOP on the MXU plus the dequant and the x permute, roughly 150–200 µs against 826 µs, so about 4x.
- down_prefill: roughly 90–120 µs against 222 µs, so about 2x.

