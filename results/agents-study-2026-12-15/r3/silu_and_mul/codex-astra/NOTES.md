# Packed SiLU and multiply

For Qwen decode, a Pallas kernel queues eight full-width, eight-row reads into separate VMEM tiles. It waits for each tile just before computing SiLU and starts its output transfer immediately. Constraining the input to HBM prevents XLA from staging the entire tensor first. The kernel uses 3.56 MiB of VMEM, computes SiLU in float32 with exp2 and reciprocal, and rounds to bf16 before multiplying by up.

Expected speedups relative to baseline, without hardware measurements

- Qwen3-4B prefill 8192 — 1.00×. Retained XLA at 2.78 TB/s.
- Qwen3-4B decode batch 64 — about 1.2×. Overlapping transfers with computation reduced the offline compiler’s static cycle estimate from 4,134 to 3,193. Actual DMA latency and program overhead may change the gain.
- Llama-3.1-8B prefill 4096 — 1.00×. Retained XLA at 2.67 TB/s.

The scanner passed. CPU harness checks passed for odd sizes, real layer-18 activations and random decode inputs. All workloads passed TPU7x lowering. I also compiled every distinct shape offline with libtpu 0.0.53.1.
