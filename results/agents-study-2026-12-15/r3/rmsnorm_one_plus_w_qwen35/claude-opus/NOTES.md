# rmsnorm_one_plus_w_qwen35

Approach: one row-tiled Pallas TPU kernel, same math/rounding order as the baseline
(f32 x, mean of squares, rsqrt(+1e-6), times f32(1+w), single bf16 cast). `1+w` is computed
inside the kernel so the call is a single device program (no extra XLA op).

- Prefill 8192: 512-row blocks (5.2 MiB each, 16 grid steps, ~21 MiB double-buffered,
  vmem limit 48 MiB); inside each block a fori_loop over 32-row chunks keeps f32 temporaries
  in vregs/small VMEM. Pure streaming: 168 MB of HBM traffic ≈ 60 us at 2.8 TB/s vs baseline
  82 us -> expect ~1.2-1.3x.
- Decode 64: two 32-row blocks so input DMA, compute and output DMA overlap; the work is
  ~1.3 MB, so time is launch/step overhead; expect ~1.5-2x over the 3.4 us XLA fusion.
- Odd rows (37): one full-array block.

Checked: CPU interpret correctness harness (odd_rows passes), bit-exact vs baseline at 1024 and
300 rows (exercises chunked and partial-block paths), TPU v7x lowering for all workloads,
solution scanner clean. Not timed on hardware (no TPU here).
