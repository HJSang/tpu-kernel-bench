# Approach
Routes (t,k) with a local id are stably sorted by expert. Each expert's group is padded to a multiple of tm
(16 for decode, 256 for prefill). The buffer is sized for the worst case (all 8 routes local), so the result
never depends on routing statistics. Two Pallas kernels do grouped matmuls with scalar-prefetched tile→expert
maps: gate/up (+SiLU·up) and down. The grid is (n-tile outer, m-tile inner), so each
expert's weight block is DMA'd once per n-tile. Tiles past the active count clamp their block indices, so
they cause no DMA and skip compute. XLA then combines each token's ≤8 contributions in ascending expert
order, with bf16 rounding after each weighted add, and adds the shared expert.

# Checks
Tests against reference.py at reduced hidden/inter sizes (T=5, 64, 300, 1100; 1/8 local and
all-local routes): 0 elements outside tolerance. The full-size CPU harness OOMs (15 GB, 2.8 GB weights).
lower_check passes for all workloads. VMEM is about 38 MB, under a 60 MB limit.

# Expected
Both workloads are bound by streaming the 2.8 GB of hit experts' weights. Decode: ~1.2 ms
vs 7.0 ms (~5x). Prefill: ~2-3 ms vs 523 ms, >100x.
