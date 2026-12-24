# rmsnorm_fwd_bwd — fused Pallas kernel

**Approach.** A single Pallas TPU kernel tiles the rows into blocks of 256 (or all rows when there are 256 or fewer). Each grid step reads x and dy (bf16) once and computes the f32 row statistics (rsqrt of the mean square, and sum(g*x)). It writes y (with the HF bf16 rounding points) and dx directly. dweight partials go into a resident (8, hidden) f32 VMEM scratch using sublane-group adds (no cross-sublane reduction per step), and that scratch is reduced and written once on the last step. When rows don't divide evenly, the last block is masked for dweight. So HBM traffic is the minimum: 2 bf16 reads and 2 bf16 writes. About 25 MiB of VMEM is used against a 48 MiB limit.

**Checked.** The CPU interpret-mode harness passes on odd_rows (37). I also checked 600 rows (the masked path) and 1024 rows against the float64 reference: the worst error was 0.36 of the tolerance. lower_check for TPU7x passes at all shapes, and scan_solution reports nothing.

**Expected speed.** The minimum traffic is 168 MB for 8192 rows and 671 MB for 32768 rows, which takes about 0.06 ms and 0.24 ms at 2.8 TB/s. The baseline's 0.123 ms and 0.460 ms suggest XLA reads the inputs more than once (separate row-reduction and column-reduction fusions). I expect roughly 1.5–1.9x on both workloads; per-step overhead and VPU work may keep it under the bandwidth bound.
