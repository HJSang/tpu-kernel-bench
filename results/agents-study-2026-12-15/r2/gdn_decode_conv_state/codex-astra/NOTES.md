# GDN decode and prefill

One Pallas grid visits requests in order, then copies unused slots. It streams each recurrent matrix into a separate output, avoiding a preliminary cache copy. Convolution and state storage use FP32. MXU products accumulate in FP32. Decode combines the K and Q projections in one MXU operation. Short sequences advance token by token. Long prefills solve 128-token triangular systems by repeated squaring, pairing each power with the value update in one wide matmul.

Both tiny workloads passed the CPU harness, including a separate run forcing the chunked path. I tested shuffled decode slots and simulated BF16 operand rounding on individual chunks. The solution scanner passed. All five shapes lowered and compiled offline for TPU7x with libtpu 0.0.53.1.

## Estimated speedups over shipped

No TPU was available for timing.

- **decode_8_h2_v8** — 1.8× from less metadata work and eliminating the empty prefill launch.
- **decode_64_h8_v24** — 1.4× from avoiding a copy of the 97.5 MiB recurrent cache.
- **mixed_8_decode_3_prefill** — 1.4× from one grid and a shorter compiler schedule for the prefill loop.
