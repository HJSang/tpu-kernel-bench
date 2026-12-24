# Packed SiLU and multiply

For Qwen decode, the Pallas kernel queues eight contiguous reads of eight packed rows each. It waits for each group separately and starts its write immediately after computing it. An HBM constraint prevents XLA from copying the entire input to VMEM before the kernel starts. The input and output buffers together use 3.56 MiB of VMEM. SiLU runs in float32 and rounds to bf16 before the bf16 multiply.

I expect about **1.2×** on qwen3_4b_decode_b64 from overlapping transfers with computation and using the native sigmoid instruction. The offline compiler estimated 2,761 cycles for the kernel versus 4,134 for the baseline fusion. Fixed program overhead should reduce the overall gain.

I expect **1.0×** on both qwen3_4b_prefill_8192 and llama31_8b_prefill_4096. I kept their XLA path because it already reaches 2.78 and 2.67 TB/s respectively. The compiled fusion windows matched the baseline.

The solution scan, both untimed CPU checks, TPU lowering for all five workloads, and offline TPU7x compilation with libtpu 0.0.53.1 all passed. No hardware timings were available.
