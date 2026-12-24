# moe_router_topk_decode solution

**Approach.** One fused Pallas kernel, chosen by shape.
- T=1: the upstream rank kernel unchanged (about 1.0x).
- 1<T<=128, E%128==0 (T=16, T=64): a transposed round loop. In-kernel 128x128
  transposes put experts down the vreg rows and tokens across the lanes. Each
  element carries key = expert<<16 | bf16 score bits. Each of the k rounds
  masks the previous winner and folds the 112 vregs elementwise in row order
  (a strict > keeps the lowest id on ties), then does one
  8-sublane reduction. Upstream's rounds each run two serial cross-lane (XLU)
  reductions, about 0.2 us per round. Here each round is roughly 560
  independent VPU ops plus a short sublane reduction.
- E=288: upstream argmax-and-mask loop.

**Checked.** CPU interpret mode: harness untimed workloads pass. A custom check
at T=1/16/64 on margin, tie and random-normal inputs with dense bias ties gives
exact IDs and weight error about 1e-7. lower_check for TPU7x passes on all
workloads. scan passes.

**Expected (no TPU here, unmeasured).** T=1 about 1.0x. T=16 and
T=64: if the loop's VPU work stays near 0.1 us per round against about
0.25 us upstream, I expect roughly 1.5-2x (about 7 us down to 4 us).
