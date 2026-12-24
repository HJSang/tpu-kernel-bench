The first Pallas kernel reuses 1,024 rows of x and dy across 19 blocks of
512 intermediate channels. It computes g, u and dh, then SiLU and its
derivative, keeping dh in float32. Only h and the bf16 MXU operands dg and
du go to HBM. Grouping eight rows together avoids two layout copies. The
second kernel accumulates both dx contributions in one float32 VMEM tile.
XLA computes the three float32 weight gradients.

The scanner passed. All four 257-token input sets passed the CPU harness
using TPU interpret mode. All shapes passed lower_check and compiled offline
with libtpu 0.0.53.1 for one TPU7x core. The timed kernels used about
47 and 44 MiB of scoped VMEM.

I expect roughly 1.17× at 4,096 tokens and 1.25× at 16,384. Both save
intermediate traffic. The larger baseline also materializes a full float32
du for dx. These estimates use compiler cycle estimates with an allowance
for stalls. No physical TPU was available for timing or numerical checks.
