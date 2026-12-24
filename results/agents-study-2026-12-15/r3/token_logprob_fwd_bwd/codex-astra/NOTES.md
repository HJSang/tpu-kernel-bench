# Token log probabilities and VJP

One Pallas program handles eight full rows. It reduces maxima in FP32, stores shifted exponentials in the gradient buffer while summing them, then scales that buffer by the negative cotangent divided by the sum. Prefetched token IDs select the 128-column vectors for gathering target logits and adding target cotangents. Double-buffered blocks use at most 30.33 MiB of VMEM.

The solution scan passed. Both small workloads passed the CPU harness, including all four input sets each. Additional checks covered uniform and shifted logits, repeated IDs, row maxima and boundary columns. All five workloads lowered for TPU7x. Native compilation and timing remain unverified.

| Workload | Estimated speedup |
|---|---:|
| qwen3_m64 | 1.4× |
| qwen3_m256 | 1.5× |
| qwen35_relaxed_m64 | 1.4× |

Timed shapes need one HBM read of logits and one write of gradients. I assumed 1.6 TB/s effective bandwidth after vector math and pipeline overhead, rising to 1.7 TB/s for 256 rows because 32 blocks amortize pipeline startup better than eight.
