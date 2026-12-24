# KDA fwd+bwd solution notes

**Approach.** Plain JAX. Each (batch, segment) is gathered into its own
zero-padded sequence, so chunks never cross a
segment boundary. Padded tokens get k=0, beta=0, log-decay=0, so they leave the state unchanged.
Chunked WY/delta-rule form with chunk 32: the exp factors use the chunk midpoint as the
reference point, so each is at most e^80 and stays finite in f32. (I+A·diagβ)^-1 comes
from nilpotent doubling. The inter-chunk recurrence is collapsed to
S_{c+1} = M_c S_c + B_c, with a custom VJP (serial reverse
chain plus one batched dM matmul). The backward pass is JAX autodiff of this compact form.
Gradients are gathered back to token order. All matmuls run at HIGHEST precision.

**Checked.** The harness check passes on all 3 workloads on CPU. Max error is ≤2% of the
tolerance across several seeds. Stress cases pass (saturated decay, full-length,
empty and length-1 segments). lower_check gives no errors and
scan_solution is clean. Not timed on a TPU.

**Expected speed.** public_training_smoke: the baseline takes 2.99 ms. This version has only 8 serial chunk steps each way and roughly 100–150
small fused kernels. I expect 0.3–0.6 ms, about 5–10× faster.
