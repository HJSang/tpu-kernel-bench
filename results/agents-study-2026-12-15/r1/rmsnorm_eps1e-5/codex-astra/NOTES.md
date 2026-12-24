I kept the plain JAX path for decode and odd rows. Prefill uses a Pallas pipeline with four 256-row buffers in each direction. Grouping rows in eights matches the HBM layout. The compiler turns both reshapes into bitcasts. Each block stays in VMEM through float32 reduction and normalization, bf16 rounding, and bf16 weight multiplication. The compiler may reassociate the float32 sum.

The submission scanner, CPU harness on odd_rows, and TPU7x lowering passed. I also tested the pipeline in TPU interpret mode with four padded odd_rows inputs and smaller blocks. Offline libtpu 0.0.53.1 compilation succeeded for all shapes. Prefill used 18.36 MiB of scoped VMEM.

Estimated speedups, without hardware measurements:

- Decode b64 should match baseline at 1.0× because the computation is unchanged.
- Prefill 8192 should reach about 1.2–1.3×. The baseline compiled into two HBM reads of x. Fusion cuts activation traffic from 192 to 128 MiB, about 48 µs at 2.8 TB/s before pipeline overhead, versus 64.65 µs measured for baseline.
