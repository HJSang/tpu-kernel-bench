# moe_router_topk_decode

**Approach.** One fused Pallas kernel; the body is picked from the shapes.
- **T=1:** shipped rank kernel and pallas_call settings, unchanged. Expect parity.
- **T in {8,16,32,64}, E%128==0:** transposed argmax-and-mask.
  - Experts are split into 128/T groups, stacked down the rows (-inf padding) and transposed once to [P,128], lane = (group, token).
  - Each of the k rounds is an elementwise max tree over vregs, then 3 sublane rolls and log2(128/T) lane rolls. A second min-reduction over the key (id<<16 | bf16 score bits) breaks ties by lowest ID and gathers the weight.
  - The shipped kernel does two 128-lane cross-lane reductions per round instead, latency-bound at about 0.3 us per round.
- **Other shapes (E=288):** upstream iterative formulation.

**Checked.** All 6 workloads pass on CPU (interpret mode). A fuzz test against the reference (random float biases, ties, 1e-7 gaps, T=1–64, E=288/896) gives exact IDs. TPU v7x lowering is clean and the scan passes. Nothing ran on a TPU.

**Expected (guesses, not measured).**
- T=16: about 1.5–2.5x (shipped 6.8 us).
- T=64: about 1.5–2x (shipped 7.7 us).
- T=1: parity.
