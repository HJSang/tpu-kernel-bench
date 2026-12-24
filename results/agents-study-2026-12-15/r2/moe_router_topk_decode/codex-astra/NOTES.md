# Decode routing

The fused Pallas kernel computes FP32 sigmoid, rounds through BF16, and adds bias in FP32. At T=16, each iteration admits all experts at the next distinct choice value. A per-row minimum selects one queued expert while the next maximum is computed independently. Keys pack the admission round, expert ID and unbiased BF16 score into positive normal FP32 bit patterns. This preserves exact ties and avoids a separate gather.

Expected speedups over shipped, without TPU measurements

- T=1, about 1.00×. The pairwise rank path is unchanged.
- T=16, roughly 1.2–1.4×. The longest chain of dependent selection reductions in lowered Mosaic falls from 32 to 17. Queue updates and hardware scheduling limit the gain.
- T=64, about 1.00×. I kept the serial path to avoid extra register pressure at this batch size.

The scanner, all three untimed CPU harness workloads, 60 additional small-shape cases, and TPU v7x lowering for all six workloads passed. The lowered Mosaic operations match shipped at T=1 and T=64. TPU compilation and timing remain unverified.
