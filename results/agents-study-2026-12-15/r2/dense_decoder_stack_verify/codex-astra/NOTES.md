I split float32 projection inputs into a bf16 leading term and two bf16 residual terms. Stacking them as rows lets a single dot reuse each weight tile. All dots use HIGHEST precision with float32 accumulation. The projections combine the two smaller products first. Attention handles cached and causal rows separately with one shared softmax, avoiding cache concatenation and keeping the 2048-position products aligned.

The static scan passed. Both small CPU workloads passed all four harness inputs. Additional small tests covered varied prefix lengths and exact argmax ties. I verified exact reconstruction across all float32 significands at exponent zero. All five workloads lowered for TPU7x.

Estimated speedups, unmeasured on TPU

- llama1b_q4_b1 — 1.12×
- llama1b_q8_b1 — 1.12×
- llama1b_q8_b4 — 1.07×

The single-request projections have just 12 or 24 packed rows, leaving room for weight reuse on the MXU. At batch four the larger partial results, especially the 47 MiB LM head intermediate, could offset more of the savings. The main uncertainty is how well XLA already reuses weights for mixed-precision dots.
