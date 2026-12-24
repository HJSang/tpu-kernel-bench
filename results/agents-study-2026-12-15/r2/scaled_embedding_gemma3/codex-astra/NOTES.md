# Gemma 3 scaled embedding

For batch-64 decode, one Pallas kernel issues 64 asynchronous reads of aligned bf16 row pairs. Each group of eight reads has its own semaphore. The kernel uses token parity to select the correct half of each packed word and expand it exactly to float32. It multiplies by 73.5 and rounds once to bf16. Valid IDs and an even vocabulary guarantee both rows exist. Scoped VMEM is 1.97 MiB.

I expect **1.3–1.6× on decode**. Packing directly into vector tiles avoids the baseline's row rearrangement and separate scaling pass. Offline TPU7x compilation scheduled 849 instruction bundles for the kernel versus 2,215 for the baseline gather alone. Memory latency limits the gain. For **8192-token prefill I expect 1.0×**. I retained the baseline's SparseCore gather and verified identical optimized HLO apart from source locations. No TPU timings were available.

Checks included the scanner, TPU lowering and offline libtpu 0.0.53.1 compilation for every shape, and all four odd-token harness cases run serially for memory. CPU TPU interpretation with a smaller vocabulary covered all 256 tile parity patterns, repeated IDs and boundary rows.
