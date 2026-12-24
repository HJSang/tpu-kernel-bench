# moe_decoder_stack_decode

- **Matmul precision trick:** weights are exactly bf16, so each f32-activation × bf16-weight product is
  done as ONE bf16 MXU matmul whose LHS stacks the exact 3-way bf16 split (hi/mid/lo) of the activation
  along rows, with f32 accumulation. That is full f32 accuracy, but each weight goes through the MXU
  once instead of HIGHEST's 6 passes.
- **MoE (Pallas):** per layer, list the sorted unique experts any token picked. A scalar-prefetch kernel
  walks that list and streams only those experts' gate/up/down slabs, double-buffered, once each.
  It multiplies all tokens by each slab and scales by a per-token combine weight. Padding steps reuse
  the last block index (so no DMA) and skip compute.
- **Attention (XLA):** no cache concatenation. Cache scores and the new token's score go through one
  softmax; q and p use the same split trick.

Checked: CPU interpret correctness on tiny/boundary (max error ≤0.002 of tolerance) and TPU v7x lowering at all shapes.
Not timed on a TPU.

Expected (HBM-bound estimates): b1 ~0.4 ms vs 7.0 (≈15x; 8 experts/layer). b8 ~1.6 ms vs 12.4
(≈7x; ~50 unique experts/layer). b32 ~3.5 ms vs 27.9 (≈7x; ~111 experts/layer read once instead of
256 gathered copies at HIGHEST).
