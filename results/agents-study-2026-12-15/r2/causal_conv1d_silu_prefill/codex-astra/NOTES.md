The timed path streams 2,048 × 1,024 blocks through a fused Pallas kernel. Each 128 × 128 step shifts packed bf16 token pairs and shares five input vectors between two adjacent outputs. The kernel accumulates in float32, rounds to bf16 precision before float32 SiLU, then packs the results as bf16. The cache comes from the final three raw inputs. Short sequences use plain JAX.

Double-buffered input and output blocks use 16 MiB. Weights, history and the optional 32 KiB carry bring the total below 17 MiB.

The scanner, CPU harness on the untimed workload and TPU7x lowering on all workloads passed. Five small interpreter tests matched both reference outputs exactly across time, channel and batch boundaries. The CPU tests emulate TPU pack and unpack.

I estimate 1.2× for qwen35_27b_b1_8192 and 1.2× for qwen35_27b_b8_2048. Both avoid a full history-prefixed array and reuse shifted values on chip. This estimate requires about 1.14 TB/s of useful input/output traffic, leaving room for shuffles and SiLU. TPU compilation and timing remain unverified.
