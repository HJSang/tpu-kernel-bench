# moe_decoder_stack_decode

**Approach.** One `jax.jit` step, layers unrolled: norms, q/k/v, RoPE, attention, residual and router in plain
JAX; the expert FFN is a Pallas kernel that streams expert slabs from HBM through a
double-buffered VMEM ring (async DMA + semaphores, next expert prefetched while the current one
computes).

* Two variants from static shapes: **gather** (one slab triple per (token, slot) pair, expert id a
  runtime index into HBM) when `batch*top_k <= experts`, else **dense** (all experts, per-row routing
  weights). Weight traffic per layer: 0.6 GB at b1, 0.6 GB at b8, 1.2 GB at b32.
* Precision: each activation × bf16-weight product is two bf16 MXU passes, with the hi/lo halves
  stacked on the row axis so the weight streams from HBM once (XLA `HIGHEST` minus the weight's zero
  low term). Attention is a flash-style merge with the new token (no cache concatenation per layer);
  garbage slots are masked to `-inf` before `exp`.

**Checked.** CPU interpret: both correctness workloads pass; moderate stand-ins for b1/b8/b32 (both
kernel paths) match the float64 oracle; TPU v7x lowering clean on all five workloads. VMEM ~20 MB.

**Expect.** ~7-10x at b1, ~4-5x at b8, ~5-6x at b32 (roofline 3.5 ms), all HBM bound.
