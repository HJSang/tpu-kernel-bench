For 4096 and 8192 tokens, a Pallas kernel keeps each head's K and V in VMEM and processes 256 queries at a time. It starts on the masked 1024-key tile, then visits only earlier tiles. Both matrix products accumulate in float32. Online softmax rescales the numerator and 128 partial sums per row, deferring the cross-lane sum and division until the end. Double-buffered inputs and outputs plus explicit scratch use at most 8.625 MiB before compiler temporaries.

The static scan passed. All six shapes lowered for TPU v7x. Both small workloads passed the CPU harness, including a separate run padded with future positions to exercise the large tile.

Expected speedups, unmeasured on TPU

- b4_s1024 and b1_s2048 each ~1×. Both generate the baseline's StableHLO.
- b1_s4096 ~3.4× and b1_s8192 ~1.7×. Skipping future tiles leaves 43 and 155 GFLOP of matrix work respectively, with no score matrix in HBM. I assumed 75 TFLOP/s effective throughput, half the dense 2048 baseline's nominal rate to allow for rescaling and VMEM spills.
