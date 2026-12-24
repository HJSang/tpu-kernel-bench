# GELU-tanh and multiply

For 64-token decode, the Pallas kernel queues eight contiguous eight-row reads, waits for each tile just before use, and writes each result asynchronously. Each tile has dedicated storage, totaling 7.875 MiB of scoped VMEM. Constraining the input to HBM prevents XLA from staging the full batch ahead of the kernel. The factored cubic uses float32, followed by float32 tanh, bf16 activation rounding and a packed bf16 multiply.

I expect **about 1.15× for decode**. The baseline processes 32 rows per tile. Smaller tiles should let computation start earlier and shorten the final write. The compiled kernel also uses fewer vector operations.

I expect **1.00× for 4096-token prefill**. The baseline already achieves about 2.53 TB/s, so I retained its JAX path and verified identical compiled loop instructions.

The scanner, odd-token CPU harness, and all TPU lowerings passed. A reduced-width decode test passed against the float64 reference in TPU interpret mode. All shapes compiled offline with libtpu 0.0.53.1. Speedups are estimates because no TPU was available.
