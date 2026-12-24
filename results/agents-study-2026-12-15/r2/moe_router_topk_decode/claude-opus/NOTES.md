# moe_router_topk_decode

The whole op is one Pallas kernel, like the shipped one.

- **T=1:** upstream rank formulation, unchanged.
- **T=8–64 (E % 128 == 0):**
  - Sigmoid, BF16 rounding, choice and the key `expert<<16 | bf16 score bits` are computed in [T,E].
  - They are restacked in-kernel into a transposed, lane-packed [W,128] layout (lane = group*T + token), padded with -inf / INT_MAX.
  - Each of the k rounds: an elementwise VPU max across vregs, then the lowest key at that max, then ONE lexicographic (choice desc, key asc) pltpu.roll butterfly (3 sublane steps + log2(128/T) lane steps), then masking.
  - The shipped kernel instead runs two serial full cross-lane reductions per round.
- **Other shapes:** upstream loop.

**Checked:**
- CPU interpret harness passes on all 6 workloads.
- TPU7x lowering is clean.
- A stress test against the reference passes (T=8/16/32/64; Gaussian, heavy-tie, all-zero and large-bias inputs; exact IDs).
- Nothing was run on a TPU.

**Expected (estimates, not measured):**
- t1 about 1.0x.
- t16 about 1.2–1.5x.
- t64 about 1.4–1.8x (shorter serial XLU chain per round).
