# hybrid_gdn_stack_decode — notes

**Approach.** Plain JAX/XLA, no Pallas. With no TPU to measure on, I kept the baseline's weight-matmul
path and only removed HBM traffic the baseline adds on states and caches:

- Attention reads `k_cache[ia]` / `v_cache[ia]` directly; the token's own row is a separate softmax
  term, so the `[cache | new row]` concatenates (a copy of every K and V cache) are gone.
- `new_rec_state` is one fused elementwise op over all 18 GDN layers, written straight to the output:
  no per-layer result plus `jnp.stack` copy.
- `k·S` and `q·S` come from one float32 HIGHEST einsum per layer instead of two.
- The width-4 conv is four elementwise terms; `new_conv_state` is one concatenate.

**Checked (CPU only).** `tiny`/`boundary` pass, error ratios identical to the baseline's. b1 and b8 real
shapes pass on one input set each; b32 not run (memory). `lower_check` and scan clean. Nothing was
timed on a TPU.

**Expected (unmeasured estimates).** b32 ~1.15–1.3x (stack copy ≈0.4 ms, cache concat ≈0.3 ms); b8
~1.1–1.15x (mostly cache concat); b1 ~1.0–1.03x, about parity, since weight streaming dominates and is
unchanged. If XLA already elided those copies, all three are at parity.
