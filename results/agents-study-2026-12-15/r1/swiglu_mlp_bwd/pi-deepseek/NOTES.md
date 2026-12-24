# swiglu_mlp_bwd — approach

The VJP is ten matmuls of identical size (T x 2560 x 9728), so MXU throughput decides everything;
memory traffic (~6 GB at 16k tokens) is secondary.

The baseline computes `dg`/`du` in float32 elementwise math, so `dg@w_gate.T`, `du@w_up.T`,
`x.T@dg`, `x.T@du` get **float32 operands**. XLA:TPU emulates a float32 dot with ~3 bf16 passes, so
4 of the 10 matmuls cost ~3x. I round `dg`/`du` to bf16 (each is an elementwise product of float32
`dh` with bf16 factors) so all ten matmuls run on the bf16 MXU with float32 accumulation. Saved
activations `g,u,a,h` and the elementwise formulas are unchanged; `dx` is bf16, weight grads float32.

Checked: `scan_solution` clean, `lower_check` null for all three shapes, real harness correctness
(4 input sets, every workload incl. 4096/16384) null on CPU. A float32-accumulate emulation at 4096
tokens vs the float64 reference puts the worst element at 0.34x the tolerance (baseline: 0.26x),
well inside the 99.9% rule.

Expected speed: 18 -> 10 bf16 pass-units of matmul, i.e. ~1.6–1.8x on both timed workloads
(2.135 -> ~1.3 ms, 9.118 -> ~5.2 ms). No new risk: if the f32 dots were not emulated, this is
not slower than the baseline.
