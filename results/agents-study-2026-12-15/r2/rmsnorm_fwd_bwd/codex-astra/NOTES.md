# RMSNorm forward and backward

The Pallas kernel processes 256 full rows per timed block. It reads x and dy once from HBM, computes both row reductions in float32, and keeps x, dy, and dy times weight in VMEM. The output loop reuses the unrounded normalization for both gradients and rounds it to bf16 before multiplying by weight for y. Sixteen float32 partial weight gradients accumulate across blocks and are summed once at the end.

Double-buffered activations use 10 MiB, scratch uses 8.06 MiB, and the remaining weight buffers bring the estimate below 19 MiB.

The static scan passed. All four CPU interpret input sets passed on 37 rows, padded to two 32-row blocks. All three workloads lowered for TPU7x. Hardware compilation, correctness on the timed shapes, and timing remain unverified.

With eight bytes of activation traffic per element, I estimate 1.32× at 8,192 rows and 1.23× at 32,768 rows. That assumes 1.8 TB/s effective throughput, allowing for vector work, VMEM traffic, and pipeline overhead relative to the 2.8 TB/s copy rate.
