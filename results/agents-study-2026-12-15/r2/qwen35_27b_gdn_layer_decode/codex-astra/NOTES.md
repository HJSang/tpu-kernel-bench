Batch 8 keeps the baseline JAX path. I expect 1.00× speed because its StableHLO matches the baseline and reading the weights alone takes about 0.27 ms at 2.8 TB/s.

For batches 3 and 64, a Pallas kernel fuses decay, prediction, delta update and readout. Each block handles eight Q/K pairs and their 24 value heads. The kernel shares normalized Q/K across triples and reduces over state rows in float32. Double-buffered blocks occupy about 6.1 MiB of VMEM. XLA handles the dense projections and surrounding operations. SiLU and sigmoid use float32 before the required bf16 rounding on this path.

I estimate 1.3× speedup at batch 64. The kernel reads the 192 MiB state once and writes it once, avoiding extra passes over the decayed and updated matrices. Actual speed depends on vector reductions and DMA overlap.

The solution scanner passed, all four batch-3 inputs passed the CPU harness in TPU interpret mode, and all three workloads lowered for TPU7x. No TPU was available to check final compilation, timed-batch correctness or performance.
