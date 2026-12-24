# rmsnorm_eps1e-5

**Approach.** For large aligned inputs (rows % 8 == 0, hidden % 128 == 0, at least 4M elements) a
row-tiled Pallas kernel: 256x4096 bf16 blocks (2 MiB), 32 grid steps, double-buffered in/out (~8 MiB
of VMEM, limit raised to 48 MiB). One HBM read per block. It computes the f32 sum of squares,
rsqrt, rounds the normalized row to bf16 and multiplies by the weight in f32. A bf16*bf16 product is
exact in f32, so rounding once equals a bf16 multiply. Small or unaligned shapes
(decode b64, odd_rows) use the baseline's plain XLA code unchanged.

**Checked.** The scan passes, lower_check gives no errors for TPU7x on all workloads, and odd_rows
passes the CPU harness. On the CPU in interpret mode, the Pallas path at 1024x4096 matches the
float64 reference and the XLA baseline bit for bit (zero difference). Nothing was timed on a TPU.

**Expected.** Prefill 8192x4096: the kernel moves 128 MiB, about 48 us at 2.8 TB/s. Against the
baseline's 64.6 us that should be about 1.2-1.3x faster, close to the HBM roofline.
Decode b64: same program as the baseline, about 1.0x; launch overhead dominates at about 3 us.
