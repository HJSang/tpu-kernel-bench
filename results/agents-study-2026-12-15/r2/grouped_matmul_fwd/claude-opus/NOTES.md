# grouped_matmul_fwd solution

**Approach.** A MegaBlocks-style Pallas kernel with much bigger tiles than the shipped one. The
shipped kernel uses (128,128,128) tiles, which means hundreds of tiny grid steps. Here each grid
step is one (m-tile, group) "visit", with tm=256 and full k and n per block. A few tiny jnp ops
build the visit list from `group_sizes` (tile, group, row range, valid flag). That list is passed
as scalar prefetch, and the index maps use it. Each step does one bf16 MXU dot with f32
accumulation, plus a row-masked `where` into the f32 output block. The output block stays in VMEM
while consecutive visits work on the same tile. Padding visits repeat the last block indices and
skip compute. Empty groups get no visits, and group indices are kept.

**Checks.** The CPU harness passes on all correctness workloads. `lower_check` gives no errors on
all 7 shapes, and the scan is clean. A custom stress test also passes (empty groups, one group
owning everything, unaligned boundaries, k=192/n=160, the m1024 timed shape): max error ~1e-5.

**Expected speed (not measured, no TPU).** At most 11 or 23 grid steps. Each rhs matrix is read
once (8–16 MB at about 2.8 TB/s, so 3–6 µs). Estimated ~10–20 µs per call against baselines of
89–248 µs, so roughly 5–15× faster on every timed workload.
