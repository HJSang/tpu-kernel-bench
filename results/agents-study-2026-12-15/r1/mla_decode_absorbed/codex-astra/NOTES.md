# Absorbed MLA decode

XLA handles the two head-wise projections. Pallas processes all 128 heads together, fetching only 512-token tiles that intersect the valid prefix. It masks the final tile before softmax and reuses the latent cache in VMEM for both matrix products. The next request starts loading during normalization and value accumulation. Explicit buffers need under 23 MiB at maximum capacity.

The kernel uses bf16 matrix inputs with float32 accumulation. It computes a stable float32 softmax over the full valid prefix before rounding probabilities to bf16. Partial maxima and sums stay in separate vector lanes until the final reductions.

The scanner passed. The CPU harness passed all four small input sets. A temporary 16-token variant also passed to exercise multiple tiles. TPU7x lowering passed every shape.

I estimate **1.4× for B8/C8192** and **1.7× for B64/C4096**. The kernel processes 75 of 128 tiles and 291 of 512 tiles respectively, avoids a second cache fetch and keeps scores off HBM. Fixed weight traffic matters more at B8. TPU compilation, correctness and timing remain unverified.
