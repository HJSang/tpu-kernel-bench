At 4096, the Pallas kernel reuses a head’s K and V in VMEM across 256-row query blocks. It masks the diagonal 512-key tile and visits only earlier tiles afterward. Both matrix products accumulate in float32. Keeping 128 partial sums per row allows one final reduction and normalization. Direct exponentiation avoids online rescaling for the specified standard-normal inputs. Extreme logits outside that regime could overflow. Double-buffered blocks plus explicit scratch use 4.5 MiB.

Expected speedups without TPU measurements

- b4_s1024, b1_s2048 and b1_s8192 each ~1×. These retain the baseline’s XLA operations. At 8192 the kernel would need 41 TFLOP/s to break even, versus 20 at 4096.
- b1_s4096 ~2× assuming 40 TFLOP/s across the tiled computation. It processes 56.25% of the dense score matrix and avoids writing scores to HBM.

The scanner, CPU harness on both small workloads and TPU7x lowering on all six passed. Padded small inputs also passed with 256×512 and 128×256 tiles. The three XLA paths matched the baseline’s StableHLO operations.
