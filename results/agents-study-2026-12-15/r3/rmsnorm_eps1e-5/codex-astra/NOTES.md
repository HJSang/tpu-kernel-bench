# RMSNorm on TPU7x

Both Pallas kernels read each activation block once, compute row statistics and normalization in float32, then round to bf16 before multiplying by the bf16 weight. The odd-row workload uses JAX.

- **Decode, 64 rows — estimated 1.1–1.2×.** Two 32-row blocks share the weight. Keeping both arguments in HBM at kernel entry lets the pipeline issue their transfers together. Offline compiler output shows the baseline reads the input twice and loads the weight separately.
- **Prefill, 8192 rows — estimated 1.15–1.3×.** Eight input and eight output buffers overlap 128-row transfers with computation in 64-row groups. This reduces activation traffic from 192 to 128 MiB. At 2.8 TB/s, moving 128 MiB takes about 48 µs before overhead, versus 64.65 µs for the baseline.

The scanner, untimed CPU harness and TPU lowering passed. I also checked both kernels against the reference on smaller inputs with interpreter race detection. All shapes compiled offline with libtpu 0.0.53.1 for one TPU7x TensorCore. Prefill used about 16.6 MiB of scoped VMEM. No TPU was available for execution or timing.
